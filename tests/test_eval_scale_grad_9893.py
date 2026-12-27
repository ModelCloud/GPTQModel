# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Eval-mode gradients through quantized scales (#9893)."""

import pytest
import torch

from gptqmodel.nn_modules.qlinear import torch as torch_linear_mod
from gptqmodel.nn_modules.qlinear.sinq import SinqLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.tritonv2 import TritonV2Linear
from gptqmodel.quantization import FORMAT


IN_FEATURES = 128
OUT_FEATURES = 64
GROUP_SIZE = 128
CODE = 9
ZERO = 8
SCALE = 0.5
WEIGHT = SCALE * (CODE - ZERO)


def _nibble_word(value: int) -> int:
    word = 0
    for lane in range(8):
        word |= value << (4 * lane)
    return word - (1 << 32) if word >= (1 << 31) else word


def _require_triton_dequant_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not torch_linear_mod._TRITON_DEQUANT_AVAILABLE:
        pytest.skip("Triton dequant is unavailable")


def _build_eval_layer(cls, device: str = "cuda"):
    is_sinq = cls is SinqLinear
    module = cls(
        bits=4,
        group_size=GROUP_SIZE,
        sym=not is_sinq,
        desc_act=False,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        pack_dtype=torch.int32,
        register_buffers=True,
        format=FORMAT.SINQ if is_sinq else FORMAT.GPTQ_V2,
        compile=False,
    ).to(device=device, dtype=torch.float16).eval()
    with torch.no_grad():
        module.qweight.fill_(_nibble_word(CODE))
        module.qzeros.fill_(_nibble_word(ZERO))
        module.scales.fill_(SCALE)
        module.g_idx.zero_()
        if is_sinq:
            module.sinq_scale.fill_(1.0)
            if hasattr(module, "sinq_zero"):
                module.sinq_zero.zero_()
    module.qzero_format(format=2)
    module.post_init()
    return module


def _input(device: str = "cuda"):
    return (
        torch.arange(IN_FEATURES, device=device, dtype=torch.float16)
        .remainder(7)
        .div(8)
        .reshape(1, IN_FEATURES)
    )


@pytest.mark.cuda
@pytest.mark.parametrize("cls", [TorchLinear, TritonV2Linear, SinqLinear])
def test_eval_scale_grad_survives_fast_paths(cls):
    _require_triton_dequant_cuda()
    module = _build_eval_layer(cls)
    module.scales.requires_grad_(True)
    x = _input()
    expected_output = (x.float().sum() * WEIGHT).to(x.dtype)
    expected_grad = (x.float() * (CODE - ZERO)).sum()

    # Warm every dispatch cache in no-grad mode first; the grad-enabled
    # forward must not reuse a fast-path verdict from this call.
    with torch.no_grad():
        no_grad_out = module(x)
    assert not no_grad_out.requires_grad

    actual = module(x)
    assert actual.requires_grad
    torch.testing.assert_close(
        actual, expected_output.expand_as(actual), rtol=0, atol=0
    )
    actual.sum().backward()

    assert module.scales.grad is not None
    torch.testing.assert_close(
        module.scales.grad,
        expected_grad.expand_as(module.scales.grad).to(module.scales.dtype),
        rtol=2e-3,
        atol=2e-3,
    )


@pytest.mark.cuda
@pytest.mark.parametrize("cls", [TorchLinear, TritonV2Linear, SinqLinear])
def test_eval_scale_and_input_grad(cls):
    _require_triton_dequant_cuda()
    module = _build_eval_layer(cls)
    module.scales.requires_grad_(True)
    x = _input().requires_grad_()

    actual = module(x)
    assert actual.requires_grad
    actual.sum().backward()

    assert x.grad is not None
    expected_x_grad = torch.full_like(x, OUT_FEATURES * WEIGHT)
    torch.testing.assert_close(x.grad, expected_x_grad, rtol=2e-3, atol=2e-3)

    assert module.scales.grad is not None
    expected_scale_grad = (x.detach().float() * (CODE - ZERO)).sum()
    torch.testing.assert_close(
        module.scales.grad,
        expected_scale_grad.expand_as(module.scales.grad).to(module.scales.dtype),
        rtol=2e-3,
        atol=2e-3,
    )


@pytest.mark.cuda
def test_sinq_eval_sinq_scale_grad():
    _require_triton_dequant_cuda()
    module = _build_eval_layer(SinqLinear)
    module.sinq_scale.requires_grad_(True)
    x = _input()

    actual = module(x)
    assert actual.requires_grad
    actual.sum().backward()

    assert module.sinq_scale.grad is not None
    expected_grad = x.float() * (OUT_FEATURES * WEIGHT)
    torch.testing.assert_close(
        module.sinq_scale.grad,
        expected_grad.to(module.sinq_scale.dtype).reshape_as(module.sinq_scale.grad),
        rtol=2e-3,
        atol=2e-3,
    )
