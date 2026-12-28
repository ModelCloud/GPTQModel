# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for extreme-scale FP8 fallback forwards (#10894)."""

import pytest
import torch

from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
from tests.fp8_test_utils import pack_fp8_module


def _build_module(
    *,
    device: str,
    method: str,
    semantics: str,
    code_value: float,
    scale_value: float,
    bias_value: float | None = None,
    features: int = 64,
) -> TorchFP8Linear:
    module = TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=features,
        out_features=features,
        bias=bias_value is not None,
        format="float8_e4m3fn",
        weight_scale_method=method,
        weight_scale_semantics=semantics,
        register_buffers=False,
    )
    weight = torch.full((features, features), code_value, dtype=torch.float32)
    shape = () if method == "tensor" else (features,)
    module.register_buffer("weight", weight.to(torch.float8_e4m3fn))
    module.register_buffer("weight_scale_inv", torch.full(shape, scale_value, dtype=torch.float32))
    if bias_value is None:
        module.register_buffer("bias", None)
    else:
        module.register_buffer("bias", torch.full((features,), bias_value, dtype=torch.float32))
    module._invalidate_compiled()
    return module.to(device).eval()


def _devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("semantics", ["multiplier", "inverse"])
@pytest.mark.parametrize("method", ["row", "tensor"])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_fp8_extreme_scale_fallback_is_finite(device, dtype, semantics, method, requires_grad):
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")
    scale = 2.0**124 if semantics == "multiplier" else 2.0**(-124)
    module = _build_module(
        device=device,
        method=method,
        semantics=semantics,
        code_value=32.0,
        scale_value=scale,
    )
    x = torch.zeros((1, 64), dtype=dtype, device=device, requires_grad=requires_grad)
    with torch.no_grad():
        x[0, 0] = 2.0**(-20)
    ctx = torch.enable_grad() if requires_grad else torch.inference_mode()
    with ctx:
        out = module(x)

    expected = torch.full((1, 64), 2.0**109, dtype=dtype, device=device)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    assert torch.equal(out, expected)

    if requires_grad:
        (out * (2.0**(-109))).sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        expected_grad = torch.full((1, 64), 2.0**26, dtype=dtype, device=device)
        assert torch.equal(x.grad, expected_grad)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("semantics", ["multiplier", "inverse"])
@pytest.mark.parametrize("requires_grad", [True, False])
def test_fp8_extreme_scale_fallback_bias_cancellation(device, semantics, requires_grad):
    if device == "cuda" and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")
    if device == "cuda" and not requires_grad:
        pytest.skip("CUDA non-grad BF16 path uses the lean epilogue")
    scale = 2.0**123 if semantics == "multiplier" else 2.0**(-123)
    module = TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=64,
        out_features=64,
        bias=True,
        format="float8_e4m3fn",
        weight_scale_method="row",
        weight_scale_semantics=semantics,
        register_buffers=False,
    )
    weight = torch.zeros((64, 64), dtype=torch.float32)
    weight[:, 0] = 16.0
    module.register_buffer("weight", weight.to(torch.float8_e4m3fn))
    module.register_buffer("weight_scale_inv", torch.full((64,), scale, dtype=torch.float32))
    module.register_buffer("bias", torch.full((64,), -(2.0**127), dtype=torch.float32))
    module._invalidate_compiled()
    module = module.to(device).eval()

    x = torch.zeros((1, 64), dtype=torch.bfloat16, device=device, requires_grad=requires_grad)
    with torch.no_grad():
        x[0, 0] = 2.0
    ctx = torch.enable_grad() if requires_grad else torch.inference_mode()
    with ctx:
        out = module(x)

    expected = torch.full((1, 64), 2.0**127, dtype=torch.bfloat16, device=device)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    assert torch.equal(out, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm runtime required")
def test_fp8_in_fp32_range_fallback_keeps_dequantize_weight(monkeypatch):
    linear = torch.nn.Linear(2, 1, bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.fill_(65536.0)
    module = TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=2,
        out_features=1,
        bias=False,
        register_buffers=False,
        format="float8_e4m3fn",
    )
    pack_fp8_module(module, linear)
    module = module.to("cuda").eval()

    seen = []
    dequantize = module.dequantize_weight

    def tracked(*args, **kwargs):
        seen.append(kwargs.get("dtype"))
        return dequantize(*args, **kwargs)

    monkeypatch.setattr(module, "dequantize_weight", tracked)
    monkeypatch.setattr(
        module,
        "_forward_unscaled_wide_matmul",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected wide path")),
    )
    x = torch.tensor([[1.0, -1.0]], device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        out = module(x)

    assert seen == [torch.float32]
    assert out.dtype == torch.float16
    assert torch.isfinite(out).all()
