# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bound the FP32 scratch used by W8A8 per-token activation quantization.

``TorchFP8Linear._quantize_input_for_scaled_mm`` casts the activation rows to
FP32, scales and clamps them, then casts to FP8. The old path allocated a full
FP32 copy plus full-size absolute-value, product, and clamp temporaries for the
whole prefill batch. The quantizer is row-independent, so the eager path now
keeps one bounded FP32 row chunk and reuses it across chunks.

These tests pin:

* bit-exact codes and per-token scales against an independent Torch formula,
  including NaN, infinities, signed zeros, tiny and huge rows;
* every branch (direct, single chunk, multi chunk) at chunk boundaries;
* a peak CUDA allocation bound that the unbounded pre-fix path exceeds;
* full forward output at a prefill size that takes the chunked path.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import gptqmodel.nn_modules.qlinear.fp8 as fp8_module
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
from tests.fp8_test_utils import pack_fp8_module


_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
_NVIDIA_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)


def _quantize_kernel(in_features: int) -> TorchFP8Linear:
    kernel = TorchFP8Linear(
        bits=8,
        group_size=-1,
        desc_act=False,
        sym=True,
        in_features=in_features,
        out_features=16,
        bias=False,
        format="float8_e4m3fn",
        weight_scale_method="tensor",
        weight_scale_semantics="inverse",
        activation_quant_method="per_token",
    )
    kernel.load_state_dict({
        "weight": torch.zeros((16, in_features), dtype=torch.float8_e4m3fn),
        "weight_scale_inv": torch.ones((), dtype=torch.float32),
    })
    return kernel.eval()


def _reference_quantize(x: torch.Tensor, fp8_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent plain-Torch formula for the per-token W8A8 operand."""
    fp8_max = torch.finfo(fp8_dtype).max
    fp32 = torch.finfo(torch.float32)
    x_f32 = x.to(torch.float32)
    abs_max = x_f32.abs().amax(dim=1, keepdim=True)
    scale_inv = torch.where(
        abs_max > 0,
        (torch.full_like(abs_max, float(fp8_max)) / abs_max.clamp_min(fp32.tiny)).clamp_max(fp32.max),
        torch.ones_like(abs_max),
    )
    codes = torch.clamp(x_f32 * scale_inv, min=-fp8_max, max=fp8_max).to(fp8_dtype)
    return codes, torch.reciprocal(scale_inv).to(torch.float32)


def _adversarial_input(shape: tuple[int, int], dtype: torch.dtype, device: str) -> torch.Tensor:
    rows, cols = shape
    torch.manual_seed(17)
    x = torch.randn(shape, dtype=dtype, device=device)
    dtype_max = float(torch.finfo(dtype).max)
    patterns = [
        torch.zeros(cols, dtype=dtype, device=device),
        torch.full((cols,), -0.0, dtype=dtype, device=device),
        torch.full((cols,), float("inf"), dtype=dtype, device=device),
        torch.full((cols,), float("-inf"), dtype=dtype, device=device),
        torch.full((cols,), float("nan"), dtype=dtype, device=device),
        torch.full((cols,), 1e-40, dtype=dtype, device=device),
        torch.full((cols,), dtype_max, dtype=dtype, device=device),
        torch.full((cols,), -dtype_max, dtype=dtype, device=device),
    ]
    for index, pattern in enumerate(patterns[:rows]):
        x[index] = pattern
    return x


def _assert_quant_equal(
    actual: tuple[torch.Tensor, torch.Tensor],
    expected: tuple[torch.Tensor, torch.Tensor],
) -> None:
    actual_codes, actual_scale = actual
    expected_codes, expected_scale = expected
    assert actual_codes.dtype == expected_codes.dtype
    assert actual_scale.dtype == expected_scale.dtype
    assert actual_codes.shape == expected_codes.shape
    assert actual_scale.shape == expected_scale.shape
    assert torch.equal(actual_codes.view(torch.uint8), expected_codes.view(torch.uint8))
    assert torch.equal(actual_scale.view(torch.uint8), expected_scale.view(torch.uint8))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fp8_per_token_quantize_matches_reference(device: str, dtype: torch.dtype):
    kernel = _quantize_kernel(4096).to(device)
    x = _adversarial_input((8, 4096), dtype, device)

    with torch.inference_mode():
        actual = kernel._quantize_input_for_scaled_mm(x)

    _assert_quant_equal(actual, _reference_quantize(x, kernel.fp8_dtype))


@pytest.mark.parametrize(
    ("direct_elements", "scratch_bytes", "rows", "cols"),
    [
        pytest.param(100, 32, 7, 4, id="direct"),
        pytest.param(0, 64, 3, 4, id="single-chunk"),
        pytest.param(0, 32, 7, 4, id="multi-chunk"),
    ],
)
def test_fp8_per_token_quantize_branches_match_reference(
    monkeypatch, direct_elements: int, scratch_bytes: int, rows: int, cols: int
):
    monkeypatch.setattr(fp8_module, "_FP8_QUANTIZE_DIRECT_ELEMENTS", direct_elements)
    monkeypatch.setattr(fp8_module, "_FP8_QUANTIZE_SCRATCH_BYTES", scratch_bytes)
    kernel = _quantize_kernel(cols)
    x = _adversarial_input((rows, cols), torch.float32, "cpu")

    with torch.inference_mode():
        actual = kernel._quantize_input_for_scaled_mm(x)

    _assert_quant_equal(actual, _reference_quantize(x, kernel.fp8_dtype))


@_CUDA
def test_fp8_per_token_quantize_peak_memory_is_bounded():
    kernel = _quantize_kernel(4096).to("cuda")
    x = torch.randn((4096, 4096), dtype=torch.bfloat16, device="cuda")

    with torch.inference_mode():
        warm = kernel._quantize_input_for_scaled_mm(x)
        del warm
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        actual = kernel._quantize_input_for_scaled_mm(x)
        torch.cuda.synchronize()
        peak_bytes = torch.cuda.max_memory_allocated() - baseline

    # The unbounded path allocated a full FP32 copy plus full-size abs,
    # product and clamp temporaries: ~192 MiB for this shape. One bounded FP32
    # chunk plus the FP8 codes is ~48 MiB.
    assert peak_bytes < 64 * 1024 * 1024, (
        f"per-token FP8 quantization peaked at {peak_bytes / 1024**2:.1f} MiB "
        "for a 4096 x 4096 BF16 batch; expected the bounded chunk path."
    )
    _assert_quant_equal(actual, _reference_quantize(x, kernel.fp8_dtype))


def _packed_per_token_kernel() -> TorchFP8Linear:
    torch.manual_seed(7)
    linear = nn.Linear(4096, 256, bias=False).eval()
    with torch.no_grad():
        linear.weight.normal_(0.0, 0.02)
    kernel = TorchFP8Linear(
        bits=8,
        group_size=-1,
        desc_act=False,
        sym=True,
        in_features=4096,
        out_features=256,
        bias=False,
        format="float8_e4m3fn",
        weight_scale_method="tensor",
        weight_scale_semantics="inverse",
        activation_quant_method="per_token",
        register_buffers=False,
    )
    pack_fp8_module(kernel, linear)
    return kernel.to("cuda").eval()


@_NVIDIA_CUDA
def test_fp8_w8a8_chunked_forward_matches_dense_oracle():
    kernel = _packed_per_token_kernel()
    x = torch.randn((4096, 4096), dtype=torch.bfloat16, device="cuda")

    with torch.inference_mode():
        output = kernel(x)
        codes, scale_a = _reference_quantize(x, kernel.fp8_dtype)

    weight = kernel.weight.to(torch.float64) / kernel.weight_scale_inv.to(torch.float64)
    expected = ((codes.to(torch.float64) * scale_a.to(torch.float64)) @ weight.t()).to(x.dtype)
    assert output.shape == (4096, 256)
    torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)


@_NVIDIA_CUDA
def test_fp8_w8a8_chunked_forward_graph_replay():
    kernel = _packed_per_token_kernel()
    x = torch.randn((4096, 4096), dtype=torch.bfloat16, device="cuda")

    with torch.inference_mode():
        # Warm up the rowwise ``_scaled_mm`` contract and the chunk loop.
        kernel(x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        static_x = x.clone()
        with torch.cuda.graph(graph):
            static_out = kernel(static_x)
        static_x.copy_(torch.randn_like(static_x))
        graph.replay()
        torch.cuda.synchronize()
        replayed = static_out.clone()
        eager = kernel(static_x)

    assert torch.equal(replayed, eager)
