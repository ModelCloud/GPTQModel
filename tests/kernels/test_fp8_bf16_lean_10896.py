# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for the BF16 FP8 lean path (#10896).

The lean W8A16 epilogue keeps the exact FP8 codes and moves the row/tensor
scale into the output. For BF16 activations, an unscaled reduction can
overflow FP32, so the lean path must protect extreme rows without doubling
the GEMM row count for ordinary in-range inputs.
"""

from __future__ import annotations

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.nn_modules.qlinear.fp8 as fp8_module


def _make_kernel(
    *,
    in_features: int = 2048,
    out_features: int = 2048,
    method: str = "row",
    semantics: str = "inverse",
    scale: float = 128.0,
    codes: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> fp8_module.TorchFP8Linear:
    module = fp8_module.TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias is not None,
        format="float8_e4m3fn",
        weight_scale_method=method,
        weight_scale_semantics=semantics,
        register_buffers=False,
    )
    if codes is None:
        codes = torch.ones((out_features, in_features), dtype=torch.float32)
    weight = codes if codes.dtype == torch.float8_e4m3fn else codes.to(torch.float8_e4m3fn)
    module.register_buffer("weight", weight)
    shape = () if method == "tensor" else (out_features,)
    module.register_buffer(
        "weight_scale_inv", torch.full(shape, scale, dtype=torch.float32)
    )
    if bias is None:
        module.register_buffer("bias", None)
    else:
        module.register_buffer("bias", bias.to(torch.float32))
    module._invalidate_compiled()
    module = module.to("cuda").eval()
    module.post_init()
    return module


class _WideGemmRows(TorchDispatchMode):
    """Record the row count of every 2-D GEMM operand seen by the dispatcher."""

    def __init__(self):
        self.rows: list[int] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (
            torch.ops.aten.mm.default,
            torch.ops.aten.mm.dtype,
            torch.ops.aten.matmul.default,
        ):
            left = args[0] if args else None
            if isinstance(left, torch.Tensor) and left.ndim == 2:
                self.rows.append(int(left.shape[0]))
        return func(*args, **(kwargs or {}))


_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA or ROCm runtime required",
)


@_CUDA
@pytest.mark.parametrize("rows", [1, 256])
@pytest.mark.parametrize("activation", [1.0, 2.0**123], ids=["ordinary", "prescaled"])
def test_fp8_bf16_lean_path_does_not_double_gemm_rows(rows, activation):
    """Both ordinary and high-magnitude inputs use one M-row GEMM."""
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")
    kernel = _make_kernel()
    x = torch.full((rows, 2048), activation, dtype=torch.bfloat16, device="cuda")

    with torch.inference_mode():
        if not fp8_module.fp8_lean_epilogue_supported(x.device, x.shape[-1]) or not kernel._lean_epilogue_eligible(x):
            pytest.skip("the CUDA lean W8A16 epilogue is unavailable on this device")
        recorder = _WideGemmRows()
        with recorder:
            actual = kernel(x)

    # The exact decoded dot is activation * 2048 / 128. The unscaled dot for
    # the high-magnitude input exceeds the FP32 range.
    expected = torch.full_like(actual, activation * 16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert recorder.rows == [rows]


@_CUDA
@pytest.mark.parametrize(("width", "gemm_rows"), [(32768, 1), (32769, 2)])
def test_fp8_bf16_lean_prescale_width_boundary(width, gemm_rows):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")
    kernel = _make_kernel(in_features=width, out_features=3, scale=2.0**16)
    x = torch.full((1, width * 2), 2.0**123, dtype=torch.bfloat16, device="cuda")[:, ::2]
    with torch.inference_mode():
        if not fp8_module.fp8_lean_epilogue_supported(x.device, 1) or not kernel._lean_epilogue_eligible(x):
            pytest.skip("the CUDA lean W8A16 epilogue is unavailable on this device")
        recorder = _WideGemmRows()
        with recorder:
            actual = kernel(x)
    torch.testing.assert_close(actual, torch.full_like(actual, width * 2.0**107), rtol=0, atol=0)
    assert recorder.rows == [gemm_rows]


@_CUDA
def test_fp8_bf16_zero_output_width_skips_prescale_and_preserves_gradients(monkeypatch):
    kernel = _make_kernel(in_features=128, out_features=0, bias=torch.empty(0))
    kernel.bias.requires_grad_()
    kernel.weight_scale_inv.requires_grad_()

    def unexpected_prescale(*args, **kwargs):
        pytest.fail("zero output width reached the CUDA prescale")

    monkeypatch.setattr(fp8_module, "fp8_lean_prescale", unexpected_prescale)
    x = torch.ones((2, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError) as error:
        kernel(x[:, :-1])
    assert "expected input width 128" in str(error.value)
    output = kernel(x)
    assert output.shape == (2, 0)
    assert output.dtype == x.dtype
    output.float().sum().backward()
    for tensor in (x, kernel.bias, kernel.weight_scale_inv):
        torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor), rtol=0, atol=0)


@_CUDA
@pytest.mark.parametrize("method", ["row", "tensor"])
@pytest.mark.parametrize("semantics", ["inverse", "multiplier"])
@pytest.mark.parametrize("with_bias", [False, True], ids=["plain", "bias-cancellation"])
def test_fp8_bf16_mixed_range_repairs_extreme_rows_against_fp64_oracle(
    method, semantics, with_bias
):
    """Ordinary and extreme rows in one batch must match the FP64 oracle."""
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")
    in_features, out_features = 128, 32
    codes = torch.zeros((out_features, in_features), dtype=torch.float32)
    large_columns = 4 if with_bias else 1
    codes[:16, :large_columns] = 256.0
    codes[16:, large_columns] = 256.0
    bias = torch.zeros(out_features, dtype=torch.float32)
    if with_bias:
        bias[:16] = -(2.0**127)
    kernel = _make_kernel(
        in_features=in_features,
        out_features=out_features,
        method=method,
        semantics=semantics,
        scale=512.0 if semantics == "inverse" else 2.0**-9,
        codes=codes,
        bias=bias if with_bias else None,
    )
    # One ordinary row and the extreme rows from the mixed-range fixture.
    x = torch.zeros((7, in_features), dtype=torch.bfloat16, device="cuda")
    x[0, :] = 1.0
    x[1:, :large_columns] = torch.tensor(
        [2.0**119, 2.0**120, -(2.0**120), 2.0**127, 2.0**125, 3.0],
        dtype=torch.bfloat16,
        device="cuda",
    ).unsqueeze(1)
    x[4:, large_columns] = torch.tensor(
        [2.0**-125, -(2.0**-125), 4.0],
        dtype=torch.bfloat16,
        device="cuda",
    )

    decoded = torch.zeros((out_features, in_features), dtype=torch.float64, device="cuda")
    decoded[:16, :large_columns] = 0.5
    decoded[16:, large_columns] = 0.5
    expected = x.double() @ decoded.t()
    if with_bias:
        expected[:, :16] -= 2.0**127
    expected = expected.to(torch.bfloat16)

    with torch.inference_mode():
        if not kernel._lean_epilogue_eligible(x):
            pytest.skip("the lean W8A16 epilogue is unavailable on this device")
        actual = kernel(x)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@_CUDA
def test_fp8_bf16_mixed_range_keeps_small_term_between_cancelling_large_terms():
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")
    kernel = _make_kernel(in_features=128, out_features=33, scale=1.0)
    x = torch.zeros((9, 128), device="cuda", dtype=torch.bfloat16)
    x[:, :3] = torch.tensor([2.0**127, 2.0**-125, -(2.0**127)], dtype=x.dtype, device=x.device)
    with torch.inference_mode():
        if not fp8_module.fp8_lean_epilogue_supported(x.device, x.shape[-1]) or not kernel._lean_epilogue_eligible(x):
            pytest.skip("the CUDA lean W8A16 epilogue is unavailable on this device")
        actual = kernel(x)
    # All codes and scales are one, so the exact sum is the middle term.
    torch.testing.assert_close(actual, torch.full_like(actual, 2.0**-125), rtol=0, atol=0)


@_CUDA
def test_fp8_bf16_lean_path_is_fullgraph_compilable():
    """The compile-time Torch fallback must stay a single clean graph."""
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")
    kernel = _make_kernel(in_features=256, out_features=64)
    x = torch.randn((4, 256), dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        if not kernel._lean_epilogue_eligible(x):
            pytest.skip("the lean W8A16 epilogue is unavailable on this device")
        eager = kernel(x)
    compiled = torch.compile(kernel, fullgraph=True, backend="eager")
    with torch.inference_mode():
        actual = compiled(x)
    torch.testing.assert_close(actual, eager, rtol=0, atol=0)


@_CUDA
def test_fp8_bf16_lean_path_is_cuda_graph_capturable():
    """The BF16 lean path must stay capture-safe for ordinary and extreme rows."""
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")
    kernel = _make_kernel(
        in_features=256, out_features=64, scale=32768.0, codes=torch.full((64, 256), 256.0)
    )
    x = torch.ones((4, 256), dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        if not fp8_module.fp8_lean_epilogue_supported(x.device, x.shape[-1]) or not kernel._lean_epilogue_eligible(x):
            pytest.skip("the CUDA lean W8A16 epilogue is unavailable on this device")
        # Warm the path before capture, as a caller would.
        eager = kernel(x)
        extreme = x.clone()
        extreme[0, :4] = torch.tensor(
            [2.0**119, 2.0**120, -(2.0**120), 2.0**127],
            dtype=torch.bfloat16,
            device="cuda",
        )
        eager_extreme = kernel(extreme)
        torch.cuda.synchronize()

        static = x.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = kernel(static)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)

        static.copy_(extreme)
        graph.replay()
        torch.cuda.synchronize()
        # The FP32 dot overflows at the final term, but decoding gives 1/128.
        expected = (extreme.double().sum(dim=1, keepdim=True) / 128).to(x.dtype)
        torch.testing.assert_close(captured, expected.expand_as(captured), rtol=0, atol=0)
        torch.testing.assert_close(captured, eager_extreme, rtol=0, atol=0)


@_CUDA
@pytest.mark.parametrize("operand", ["scale", "matrix_scale", "bias"])
def test_fp8_bf16_lean_broadcasts_singleton_metadata(operand):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")
    out_features = 33
    kernel = _make_kernel(in_features=128, out_features=out_features, method="tensor")
    # The other values share the allocation but are outside the logical view.
    metadata = torch.arange(1, out_features + 1, device="cuda", dtype=torch.float32)
    if operand in ("scale", "matrix_scale"):
        kernel.weight_scale_inv = metadata[:1] if operand == "scale" else metadata[:1, None]
        expected_value = 128.0
    else:
        kernel.bias = metadata[:1]
        expected_value = 2.0
    x = torch.ones((9, 128), dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        if not fp8_module.fp8_lean_epilogue_supported(x.device, x.shape[-1]) or not kernel._lean_epilogue_eligible(x):
            pytest.skip("the CUDA lean W8A16 epilogue is unavailable on this device")
        actual = kernel(x)
    torch.testing.assert_close(actual, torch.full_like(actual, expected_value), rtol=0, atol=0)


@_CUDA
def test_fp8_bf16_lean_preserves_bias_gradient_after_inference():
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")
    kernel = _make_kernel(in_features=128, out_features=33, bias=torch.zeros(33))
    kernel.bias.requires_grad_()
    x = torch.ones((9, 128), dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        if not fp8_module.fp8_lean_epilogue_supported(x.device, x.shape[-1]) or not kernel._lean_epilogue_eligible(x):
            pytest.skip("the CUDA lean W8A16 epilogue is unavailable on this device")
        eager = kernel(x)
    actual = kernel(x)
    torch.testing.assert_close(actual, eager, rtol=0, atol=0)
    actual.float().sum().backward()
    torch.testing.assert_close(
        kernel.bias.grad, torch.full_like(kernel.bias, x.shape[0]), rtol=0, atol=0
    )


@_CUDA
@pytest.mark.parametrize("semantics", ["inverse", "multiplier"])
def test_fp8_bf16_lean_preserves_finite_bias_cancellation(semantics):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")
    scale = 5.0 if semantics == "inverse" else 1.0 + 2.0**-23
    activation = 1.5 * 2.0**126
    scaled = activation / scale if semantics == "inverse" else activation * scale
    # The rounded bias cancels the FP32 scaled product, leaving an FP64 residual.
    bias = -torch.full((33,), scaled, dtype=torch.float32)
    codes = torch.zeros((33, 128))
    codes[:, 0] = 1
    kernel = _make_kernel(
        in_features=128, out_features=33, method="tensor", semantics=semantics,
        scale=scale, codes=codes, bias=bias,
    )
    x = torch.zeros((9, 128), device="cuda", dtype=torch.bfloat16)
    x[:, 0] = activation
    expected = (scaled + bias.double()).to(device=x.device, dtype=x.dtype).expand(9, -1)
    assert torch.count_nonzero(expected) == expected.numel()
    with torch.inference_mode():
        if not fp8_module.fp8_lean_epilogue_supported(x.device, x.shape[-1]) or not kernel._lean_epilogue_eligible(x):
            pytest.skip("the CUDA lean W8A16 epilogue is unavailable on this device")
        actual = kernel(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@_CUDA
@pytest.mark.parametrize("inverse", [False, True])
def test_lean_cuda_strided_repairs(inverse):
    if not fp8_module.fp8_lean_epilogue_supported(torch.device("cuda"), 3):
        pytest.skip("requires native FP8 CUDA kernels")
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.tensor([[8, 1, -8], [4, 2, 1], [1, 2, 3]], device="cuda", dtype=torch.bfloat16)
        codes = torch.arange(3 * 259, device="cuda").reshape(3, 259).to(torch.bfloat16).t()
        product = torch.zeros((259, 3), device="cuda").t()
        product[1] = float("inf")
        product[2] = 3
        restore = torch.tensor([-4., 1., 1.], device="cuda")
        scale = torch.linspace(0.5, 1.5, 518, device="cuda")[::2]
        bias = -(3 / scale if inverse else 3 * scale)
        actual = fp8_module.fp8_lean_epilogue(
            product, x, codes, scale, bias, restore, inverse=inverse, min_activation=0.5,
        )
        # Mixed row restores only its withheld middle term. The second
        # row needs a full dot and the last row needs FP64 cancellation.
        expected = product.double()
        expected[0] = codes[:, 1]
        expected[1] = codes.double() @ x[1].double()
        expected = expected / scale if inverse else expected * scale
        torch.testing.assert_close(actual, (expected + bias).bfloat16(), rtol=0, atol=0)
