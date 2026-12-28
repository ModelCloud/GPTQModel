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
def test_fp8_bf16_ordinary_lean_path_does_not_double_gemm_rows(rows):
    """Ordinary BF16 inputs must not concatenate a second GEMM operand."""
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")
    kernel = _make_kernel()
    x = torch.ones((rows, 2048), dtype=torch.bfloat16, device="cuda")

    with torch.inference_mode():
        if not kernel._lean_epilogue_eligible(x):
            pytest.skip("the lean W8A16 epilogue is unavailable on this device")
        recorder = _WideGemmRows()
        with recorder:
            actual = kernel(x)

    # Independent FP64 oracle for ones codes, inverse scale 128, ones input:
    # sum_k 1 * (1 / 128) = 2048 / 128 = 16.
    expected = torch.full((rows, 2048), 16.0, dtype=torch.bfloat16, device="cuda")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert recorder.rows, "the lean path must execute a GEMM"
    assert max(recorder.rows) == rows, (
        f"ordinary BF16 input doubled the GEMM rows: {recorder.rows}"
    )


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
    kernel = _make_kernel(in_features=256, out_features=64)
    x = torch.ones((4, 256), dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        if not kernel._lean_epilogue_eligible(x):
            pytest.skip("the lean W8A16 epilogue is unavailable on this device")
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
        torch.testing.assert_close(captured, eager_extreme, rtol=0, atol=0)
