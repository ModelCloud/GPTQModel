# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


import weakref
from contextlib import nullcontext

import pytest
import torch

import gptqmodel.nn_modules.qlinear.fp8 as fp8_module
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
from tests.fp8_test_utils import install_fp8_payload, pack_fp8_module


def test_fp8_packing_preserves_fp32_bias_range():
    linear = torch.nn.Linear(4, 1, bias=True, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.fill_(70000.0)
    module = TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=4,
        out_features=1,
        bias=True,
        register_buffers=False,
        format="float8_e4m3fn",
    )
    install_fp8_payload(
        module,
        linear,
        torch.zeros((1, 4), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
    )

    output = module(torch.zeros((2, 4), dtype=torch.float32))

    assert module.bias.dtype == torch.float32
    assert torch.equal(output, torch.full((2, 1), 70000.0))


def test_fp8_bias_free_fallback_keeps_decoded_weight_range():
    """A finite cancellation must not NaN because the decoded weight narrowed."""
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

    x = torch.tensor([[1.0, -1.0]], dtype=torch.float16)
    decoded = module.weight.float() / module.weight_scale_inv.float().view(-1, 1)
    expected = (x.double() @ decoded.double().T).half()

    actual = module(x)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype,input_value", [
    (torch.float16, 70.0),
    (torch.bfloat16, 68.5),
])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("cpu_autocast", [False, True])
def test_fp8_cpu_bias_cancels_before_output_rounding(
    monkeypatch, dtype, input_value, sign, compiled, cpu_autocast
):
    linear = torch.nn.Linear(1, 1, bias=True, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.fill_(-1000.0 * sign)
        linear.bias.fill_(70000.0 * sign)
    module = TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=1,
        out_features=1,
        bias=True,
        register_buffers=False,
        format="float8_e4m3fn",
    )
    pack_fp8_module(module, linear)
    x = torch.full((2, 1), input_value, dtype=dtype)

    # Decode the stored payload independently in FP32; include the bias before
    # rounding the visible result to the activation dtype.
    decoded = module.weight.float() / module.weight_scale_inv.float()[:, None]
    oracle = (x.float() @ decoded.T + module.bias.float()).to(dtype)
    packed_bytes = module.weight.view(torch.uint8).clone()
    dequant_refs = []
    dequantize = module.dequantize_weight

    def tracked_dequantize(*args, **kwargs):
        weight = dequantize(*args, **kwargs)
        dequant_refs.append(weakref.ref(weight))
        return weight

    monkeypatch.setattr(module, "dequantize_weight", tracked_dequantize)
    if compiled:
        module._compiled_forward = lambda value, bias=None: module._forward_dequant_matmul(value, bias=bias)
    context = torch.autocast("cpu", dtype=torch.bfloat16) if cpu_autocast else nullcontext()
    with torch.inference_mode(), context:
        first = module(x)
        second = module(x)

    assert first.dtype == dtype
    torch.testing.assert_close(first, oracle, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(second, first, rtol=0, atol=0)
    assert module.weight.dtype == torch.float8_e4m3fn
    assert torch.equal(module.weight.view(torch.uint8), packed_bytes)
    assert module.weight_scale_inv.dtype == torch.float32
    assert module.bias.dtype == torch.float32
    assert all(ref() is None for ref in dequant_refs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm runtime required")
@pytest.mark.parametrize("dtype,input_value", [
    (torch.float16, 70.0),
    (torch.bfloat16, 68.5),
])
def test_fp8_gpu_native_gemm_keeps_bias_wide(dtype, input_value):
    """#3737: a bias wider than the activation dtype must reach the epilogue.

    #4716 keeps this layer on the native GEMM: the decoded weight is narrowed
    to the activation dtype and the 70000 bias is added in the FP32 epilogue.
    The old assertion compared against an un-narrowed FP32 dequant, i.e. the
    fallback path that #4716 deliberately removed for this layer.
    """
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")
    linear = torch.nn.Linear(1, 1, bias=True, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.fill_(-1000.0)
        linear.bias.fill_(70000.0)
    module = TorchFP8Linear(
        bits=8, group_size=-1, sym=True, desc_act=False,
        in_features=1, out_features=1, bias=True,
        register_buffers=False, format="float8_e4m3fn",
    )
    pack_fp8_module(module, linear)
    module = module.to("cuda")
    x = torch.full((2, 1), input_value, device="cuda", dtype=dtype)
    decoded = module.weight.float() / module.weight_scale_inv.float()[:, None]
    # The native path narrows the decoded weight to the activation dtype.
    oracle = (x.float() @ decoded.to(dtype).float().T + module.bias.float()).to(dtype)

    with torch.inference_mode():
        actual = module(x)

    assert actual.dtype == dtype
    # Rounding the decoded weight to the activation dtype moves |x.w| by at
    # most one ulp (finfo.eps) of that dtype: 2^-10 for fp16, 2^-7 for bf16.
    # A bias narrowed to fp16 overflows to inf; a dropped bias leaves
    # ~|x.w| = 68500-70000, far outside this bound.
    bound = float(torch.finfo(dtype).eps) * abs(float(input_value) * -1000.0)
    assert module.bias.dtype == torch.float32
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, oracle, rtol=0, atol=bound)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm runtime required")
@pytest.mark.parametrize("dtype,input_value", [
    (torch.float16, 35008.0),
    (torch.bfloat16, 35008.0),
])
def test_fp8_gpu_scaled_mm_adds_fp32_bias_before_rounding(dtype, input_value):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")
    linear = torch.nn.Linear(16, 16, bias=True, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.zero_()
        linear.weight[0, 0] = -2.0
        linear.bias.zero_()
        linear.bias[0] = 70000.0
    module = TorchFP8Linear(
        bits=8, group_size=-1, sym=True, desc_act=False,
        in_features=16, out_features=16, bias=True,
        register_buffers=False, format="float8_e4m3fn",
        weight_scale_method="tensor",
        activation_quant_method="per_token",
    )
    pack_fp8_module(module, linear)
    module = module.to("cuda")
    x = torch.zeros((1, 16), device="cuda", dtype=dtype)
    x[0, 0] = input_value
    if not module._can_use_scaled_mm(x):
        pytest.skip("Native FP8 scaled matmul unavailable")
    try:
        module._forward_scaled_mm(x)
    except Exception as exc:
        pytest.skip(f"Native FP8 scaled matmul unavailable: {exc}")

    decoded = module.weight.float() / module.weight_scale_inv.float()
    oracle = (x.float() @ decoded.T + module.bias.float()).to(dtype)
    with torch.inference_mode():
        actual = module(x)

    assert not module._scaled_mm_hard_disabled
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, oracle, rtol=2e-3, atol=2e-3)


def _bias_free_fp8_module(weight: torch.Tensor) -> TorchFP8Linear:
    linear = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.copy_(weight)
    module = TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=weight.shape[1],
        out_features=weight.shape[0],
        bias=False,
        register_buffers=False,
        format="float8_e4m3fn",
    )
    pack_fp8_module(module, linear)
    return module


def test_fp8_decoded_weight_bound_tracks_reload():
    """The range decision must be recomputed after the payload changes."""
    module = _bias_free_fp8_module(torch.ones(1, 2))
    assert module._weights_fit_activation_dtype(torch.float16)

    big = torch.nn.Linear(2, 1, bias=False, dtype=torch.float32)
    with torch.no_grad():
        big.weight.fill_(65536.0)
    pack_fp8_module(module, big)
    assert not module._weights_fit_activation_dtype(torch.float16)


def _forward_path(module: TorchFP8Linear, x: torch.Tensor) -> str:
    """Which W8A16 path this device takes for ``x``.

    ``lean`` is the #5173 code-cast + FP32-epilogue GEMM; ``dequant`` is the
    dequantize -> narrow -> matmul fallback. A HIP build uses the lean path
    only when its measured native FP8 cast is bit-exact (#5429); every other
    HIP build stays on the dequant path (#5325 B3).
    """

    return "lean" if module._lean_epilogue_eligible(x) else "dequant"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm runtime required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp8_bias_free_cuda_in_range_weights_keep_native_path(monkeypatch, dtype):
    """In-range decoded weights must take the code-cast + FP32-epilogue GEMM.

    Before #5146 this asserted that ``dequantize_weight`` was called with the
    activation dtype. The leaner path does not materialise a decoded weight at
    all: it casts the exact FP8 codes and applies the row scale to the FP32
    product, so no FP32 dense weight or transpose copy is made.

    A HIP build whose native FP8 cast probe rejects the device cannot use the
    lean path (#5429), so it must keep the dequantize -> narrow -> matmul
    fallback and narrow the oracle to match (#5325 B3).
    """
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")
    generator = torch.Generator().manual_seed(0)
    module = _bias_free_fp8_module(torch.randn(32, 64, generator=generator) * 0.02)
    module = module.to("cuda")
    x = torch.randn(8, 64, device="cuda", dtype=dtype)

    dequantized = []
    dequantize = module.dequantize_weight

    def tracked(*args, **kwargs):
        dequantized.append(kwargs.get("dtype"))
        return dequantize(*args, **kwargs)

    lean_calls = []
    lean = module._forward_lean_scaled_matmul

    def counted_lean(value, bias=None):
        lean_calls.append(value.dtype)
        return lean(value, bias=bias)

    monkeypatch.setattr(module, "dequantize_weight", tracked)
    monkeypatch.setattr(module, "_forward_lean_scaled_matmul", counted_lean)
    path = _forward_path(module, x)
    with torch.inference_mode():
        output = module(x)

    decoded = module.weight.double() / module.weight_scale_inv.double().view(-1, 1)
    if path == "lean":
        assert lean_calls == [dtype]
        assert dequantized == []
    else:
        # ROCm keeps dequantize -> narrow -> matmul when the native cast probe
        # rejects the device.
        assert lean_calls == []
        assert dequantized == [dtype]
        decoded = decoded.to(dtype).double()
    assert output.dtype == dtype
    assert torch.isfinite(output).all()
    oracle = (x.double() @ decoded.T).to(dtype)
    torch.testing.assert_close(output, oracle, rtol=2e-3, atol=2e-3)


def test_hip_without_the_native_cast_uses_the_dequant_path(monkeypatch):
    """#5325 B3: simulate a HIP build that fails the native FP8 cast probe.

    The module then keeps dequantize -> narrow -> matmul. The same gate selects
    the lean path when the probe reports a bit-exact cast.
    """

    module = _bias_free_fp8_module(torch.randn(32, 64) * 0.02)
    x = torch.randn(8, 64, dtype=torch.float16)
    monkeypatch.setattr(fp8_module, "IS_ROCM", True)
    monkeypatch.setattr(fp8_module, "_NATIVE_FP8_CAST_SUPPORT", {})
    monkeypatch.setattr(fp8_module, "_probe_must_wait", lambda: False)
    # The CPU tensor stands in for a GPU activation: only the cast gate below
    # should decide between the lean and dequant paths.
    monkeypatch.setattr(module, "_native_gemm_eligible", lambda *args, **kwargs: True)

    monkeypatch.setattr(
        fp8_module, "_probe_native_fp8_cast", lambda *args: torch.tensor(False)
    )
    assert _forward_path(module, x) == "dequant"

    monkeypatch.setattr(fp8_module, "_NATIVE_FP8_CAST_SUPPORT", {})
    monkeypatch.setattr(
        fp8_module, "_probe_native_fp8_cast", lambda *args: torch.tensor(True)
    )
    assert _forward_path(module, x) == "lean"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm runtime required")
def test_fp8_bias_free_cuda_out_of_range_weights_stay_wide(monkeypatch):
    """A decoded weight above the FP16 finite range must keep the wide path."""
    module = _bias_free_fp8_module(torch.full((1, 2), 65536.0)).to("cuda")
    x = torch.tensor([[1.0, -1.0]], device="cuda", dtype=torch.float16)

    seen = []
    dequantize = module.dequantize_weight

    def tracked(*args, **kwargs):
        seen.append(kwargs.get("dtype"))
        return dequantize(*args, **kwargs)

    monkeypatch.setattr(module, "dequantize_weight", tracked)
    with torch.inference_mode():
        output = module(x)

    assert seen == [torch.float32]
    assert output.dtype == torch.float16
    assert torch.isfinite(output).all()


def _fp8_bias_cancellation_module(k, n, method, semantics, exp, bias_sign, code):
    module = TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=k,
        out_features=n,
        bias=True,
        format="float8_e4m3fn",
        weight_scale_method=method,
        weight_scale_semantics=semantics,
    )
    module.weight.zero_()
    module.weight[:, 0] = -bias_sign * code
    module.weight_scale_inv.fill_(2.0**exp if semantics == "multiplier" else 2.0**(-exp))
    module.bias.fill_(bias_sign * 2.0 ** (exp + 4))
    return module.eval()


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")),
])
@pytest.mark.parametrize("semantics", ["multiplier", "inverse"])
@pytest.mark.parametrize("method", ["tensor", "row"])
@pytest.mark.parametrize("code", [16, 32])
@pytest.mark.parametrize("exp,bias_sign", [(123, -1.0), (123, 1.0), (120, -1.0)])
def test_fp8_epilogue_cancels_scaled_overflow_with_bias(device, semantics, method, exp, bias_sign, code, monkeypatch):
    """Scaled FP32 product overflowing before bias cancellation keeps BF16 finite."""
    if device == "cuda" and (
        not torch.cuda.is_bf16_supported()
        or not fp8_module._native_fp8_cast_supported(torch.device("cuda"), torch.float8_e4m3fn, torch.bfloat16)
    ):
        pytest.skip("Lean BF16 FP8 GEMM unavailable on this device")
    k = n = 64
    bias_mag = 2.0 ** (exp + 4)
    module = _fp8_bias_cancellation_module(k, n, method, semantics, exp, bias_sign, code).to(device)

    x = torch.zeros((1, k), device=device, dtype=torch.bfloat16)
    x[0, 0] = 32.0 / code
    expected = torch.full((1, n), (-bias_sign) * bias_mag, device=device, dtype=torch.bfloat16)

    with torch.inference_mode():
        assert module._lean_epilogue_eligible(x) == (device == "cuda")
        output = module(x)

    assert output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()
    assert torch.equal(output, expected)

    if device == "cuda":
        # Exercise the Torch fallback even when native CUDA handles the first call.
        monkeypatch.setattr(fp8_module, "fp8_lean_epilogue_supported", lambda *_: False)
        with torch.inference_mode():
            assert torch.equal(module(x), expected)


@pytest.mark.parametrize("code", [16, 32])
def test_fp8_cpu_inductor_recovers_nonfinite_epilogue(code):
    module = _fp8_bias_cancellation_module(64, 32, "row", "inverse", 123, -1.0, code)
    module.optimize(fullgraph=True)
    x = torch.zeros((2, 64), dtype=torch.bfloat16)
    with torch.inference_mode():
        for activation, expected in ((1.0, 0.0), (2.0, 2.0**127)):
            x[:, 0] = activation * 16 / code
            result = module(x)
            assert module._compiled_forward is not None
            assert torch.equal(result, torch.full((2, 32), expected, dtype=torch.bfloat16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm runtime required")
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("fmt,code", [(torch.float8_e4m3fn, 16.0), (torch.float8_e5m2, float("inf"))])
def test_fp8_lean_epilogue_preserves_genuine_overflow_without_cancel(fmt, code, has_bias):
    """Without a cancelling bias, an overflowed scaled product still returns inf."""
    if not torch.cuda.is_bf16_supported() or not fp8_module._native_fp8_cast_supported(
        torch.device("cuda"), fmt, torch.bfloat16
    ):
        pytest.skip("Lean BF16 FP8 GEMM unavailable on this device")
    k = n = 64
    module = TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=k,
        out_features=n,
        bias=has_bias,
        format=str(fmt).removeprefix("torch."),
        weight_scale_method="tensor",
        weight_scale_semantics="multiplier",
    )
    weight = torch.zeros((n, k), dtype=torch.float32)
    weight[:, 0] = code
    module.weight.copy_(weight.to(fmt))
    module.weight_scale_inv.fill_(2.0**123)
    if has_bias:
        module.bias.fill_(2.0**127)
    module = module.to("cuda").eval()

    x = torch.zeros((1, k), device="cuda", dtype=torch.bfloat16)
    x[0, 0] = 2.0
    with torch.inference_mode():
        assert module._lean_epilogue_eligible(x)
        output = module(x)
    assert torch.isposinf(output).all()
