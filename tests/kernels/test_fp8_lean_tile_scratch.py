# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded output-column tiling for the BF16 FP8 lean CUDA path.

The lean path used to cast the whole FP8 weight to the activation dtype and
hold the full FP32 product beside it.  Output columns are independent in the
reduction, so the forward now casts and GEMMs bounded panels and writes them
into one strided output.  These tests pin the tile policy, the peak transient
memory bound, the FP64 oracle parity across tile boundaries and metadata
slices, and CUDA-graph capture of the tiled launch.
"""

from __future__ import annotations

import pytest
import torch

import gptqmodel.nn_modules.qlinear.fp8 as fp8_module
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear


_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required"
)
_MIB = 1024 * 1024


def _make_kernel(
    out_features: int,
    in_features: int,
    *,
    method: str = "row",
    semantics: str = "inverse",
    scale: float | torch.Tensor = 128.0,
    codes: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> TorchFP8Linear:
    module = TorchFP8Linear(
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
    module.register_buffer("weight", codes.to(torch.float8_e4m3fn))
    if isinstance(scale, torch.Tensor):
        scale_tensor = scale.to(torch.float32)
    elif method == "tensor":
        scale_tensor = torch.full((), scale, dtype=torch.float32)
    elif method == "row":
        scale_tensor = torch.full((out_features,), scale, dtype=torch.float32)
    else:
        raise ValueError("block scaling is covered by the block decode suite")
    module.register_buffer("weight_scale_inv", scale_tensor)
    module.register_buffer(
        "bias", None if bias is None else bias.to(torch.float32)
    )
    module._invalidate_compiled()
    module = module.to("cuda").eval()
    module.post_init()
    return module


def _peak_cuda_mib(fn) -> float:
    with torch.inference_mode():
        output = fn()
        del output
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        output = fn()
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - baseline) / _MIB
        del output
    torch.cuda.empty_cache()
    return peak


def _force_full_width(monkeypatch) -> None:
    helper = getattr(fp8_module, "_lean_tile_columns", None)
    if helper is not None:
        monkeypatch.setattr(
            fp8_module,
            "_lean_tile_columns",
            lambda out_features, *args: out_features,
        )


def test_fp8_lean_tile_policy_selects_bounded_power_of_two_panels():
    helper = getattr(fp8_module, "_lean_tile_columns", None)
    assert helper is not None, "the lean path must expose its tile policy"
    small_budget = fp8_module._FP8_LEAN_TILE_SMALL_ROW_BYTES
    small_code = fp8_module._FP8_LEAN_CODE_SMALL_ROW_BYTES
    large_budget = fp8_module._FP8_LEAN_TILE_BYTES
    large_code = fp8_module._FP8_LEAN_CODE_BYTES

    # A 32 MiB panel stays under the 48 MiB decode budget.
    assert helper(4096, 4096, 1, small_budget, small_code) == 4096
    # Wider projections split on power-of-two output-column panels.
    assert helper(14336, 4096, 1, small_budget, small_code) == 4096
    # A 1024-column panel is 28 MiB of code, inside the 32 MiB code cap.
    assert helper(4096, 14336, 1, small_budget, small_code) == 1024
    # The code cap rejects a 2048-column panel at 11008 features.
    assert helper(4096, 11008, 256, small_budget, small_code) == 1024
    # A 4096-column prefill tile would be exactly 64 MiB of code+product;
    # the strict budget keeps the 2048-column panel.
    assert helper(4096, 4096, 2048, large_budget, large_code) == 2048
    assert helper(14336, 4096, 2048, large_budget, large_code) == 2048
    # Tiny outputs fall back to the narrowest candidate panel.
    assert helper(256, 4096, 4096, 1 * _MIB, 1 * _MIB) == 128


@_CUDA
@pytest.mark.parametrize("rows", [1, 2048])
def test_fp8_bf16_lean_tiled_path_bounds_peak_scratch(monkeypatch, rows):
    out_features, in_features = 14336, 4096
    module = _make_kernel(out_features, in_features)
    x = torch.ones((rows, in_features), dtype=torch.bfloat16, device="cuda")

    _force_full_width(monkeypatch)
    with torch.inference_mode():
        baseline = module(x)
    base_peak = _peak_cuda_mib(lambda: module(x))

    monkeypatch.undo()
    with torch.inference_mode():
        tiled = module(x)
    tiled_peak = _peak_cuda_mib(lambda: module(x))

    expected = in_features / 128.0
    assert torch.isfinite(tiled).all()
    torch.testing.assert_close(
        tiled, torch.full_like(tiled, expected), rtol=0, atol=0
    )
    torch.testing.assert_close(
        tiled, baseline, rtol=0, atol=0
    )
    # The tiled path casts and GEMMs one bounded panel instead of the whole
    # 112 MiB code plane; the exact bound depends on the allocator and cuBLAS
    # workspace, so assert a clear relative reduction.
    assert tiled_peak < base_peak * 0.6, (
        f"tiled peak {tiled_peak:.2f} MiB vs full {base_peak:.2f} MiB"
    )
    assert tiled_peak < 160.0


@_CUDA
@pytest.mark.parametrize("semantics", ["inverse", "multiplier"])
@pytest.mark.parametrize("method", ["row", "tensor"])
def test_fp8_bf16_lean_tiled_path_matches_fp64_oracle(method, semantics):
    out_features, in_features, rows = 8192, 128, 2048
    generator = torch.Generator(device="cuda").manual_seed(11)
    codes = torch.rand(
        (out_features, in_features), generator=generator, device="cuda"
    )
    codes = (codes * 2.0 - 1.0).to(torch.float8_e4m3fn)
    scale_value = 1.5 if semantics == "inverse" else 0.75
    scale = torch.linspace(
        scale_value, scale_value * 1.5, out_features, device="cuda"
    )
    if method == "tensor":
        scale = scale[:1]
    bias = torch.linspace(
        -0.5, 0.5, out_features, dtype=torch.float32, device="cuda"
    )
    module = _make_kernel(
        out_features,
        in_features,
        method=method,
        semantics=semantics,
        scale=scale,
        codes=codes,
        bias=bias,
    )
    x = torch.randn(
        (rows, in_features), generator=generator, dtype=torch.bfloat16, device="cuda"
    )

    with torch.inference_mode():
        actual = module(x)

    # The fixture is wide enough that the shipped policy splits it into two
    # 4096-column tiles; verify the tile boundary and both extremes.
    columns = [0, 1, 2047, 4095, 4096, 4097, 6143, out_features - 1]
    rows_to_check = [0, 1, rows // 2, rows - 1]
    selected = actual[rows_to_check][:, columns]
    assert selected.dtype == x.dtype

    weight = module.weight[columns].to(torch.float64)
    scale64 = module.weight_scale_inv.to(torch.float64)
    if method == "row":
        scale_cols = scale64[columns].view(-1, 1)
    else:
        scale_cols = scale64.reshape(1, 1)
    decoded = (
        weight / scale_cols
        if semantics == "inverse"
        else weight * scale_cols
    )
    bias_cols = bias[columns].to(torch.float64)
    expected = (
        x[rows_to_check].to(torch.float64) @ decoded.t() + bias_cols
    ).to(torch.bfloat16)
    # Both operands are BF16 and the output is rounded once to BF16; allow one
    # extra rounding step from the FP32 GEMM reduction order.
    torch.testing.assert_close(selected, expected, rtol=0.02, atol=0.02)


@_CUDA
@pytest.mark.parametrize("with_bias", [False, True], ids=["plain", "bias-cancellation"])
def test_fp8_bf16_lean_tiled_path_repairs_mixed_range_rows(with_bias):
    out_features, in_features, rows = 8192, 128, 2048
    codes = torch.zeros((out_features, in_features), dtype=torch.float32)
    half = out_features // 2
    large_columns = 4 if with_bias else 1
    codes[:half, :large_columns] = 256.0
    codes[half:, large_columns] = 256.0
    bias = torch.zeros(out_features, dtype=torch.float32)
    if with_bias:
        bias[:half] = -(2.0**127)
    module = _make_kernel(
        out_features,
        in_features,
        scale=512.0,
        codes=codes,
        bias=bias if with_bias else None,
    )
    x = torch.zeros((rows, in_features), dtype=torch.bfloat16, device="cuda")
    x[0, :] = 1.0
    x[1:7, :large_columns] = torch.tensor(
        [2.0**119, 2.0**120, -(2.0**120), 2.0**127, 2.0**125, 3.0],
        dtype=torch.bfloat16,
        device="cuda",
    ).unsqueeze(1)
    x[4:7, large_columns] = torch.tensor(
        [2.0**-125, -(2.0**-125), 4.0],
        dtype=torch.bfloat16,
        device="cuda",
    )

    with torch.inference_mode():
        actual = module(x)

    rows_to_check = [0, 1, 2, 3, 4, 5, 6, rows - 1]
    columns = [0, 1, half - 1, half, half + 1, out_features - 1]
    selected = actual[rows_to_check][:, columns]
    decoded = torch.zeros(
        (out_features, in_features), dtype=torch.float64, device="cuda"
    )
    decoded[:half, :large_columns] = 0.5
    decoded[half:, large_columns] = 0.5
    expected = x[rows_to_check].double() @ decoded[columns].t()
    if with_bias:
        expected[:, : len([c for c in columns if c < half])] -= 2.0**127
    expected = expected.to(torch.bfloat16)
    torch.testing.assert_close(selected, expected, rtol=0, atol=0)


@_CUDA
def test_fp8_bf16_lean_tiled_path_is_cuda_graph_capturable():
    out_features, in_features, rows = 8192, 128, 2048
    module = _make_kernel(out_features, in_features)
    x = torch.randn((rows, in_features), dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        eager = module(x)
        static = x.clone()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = module(static)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)

        changed = torch.randn_like(x)
        static.copy_(changed)
        graph.replay()
        torch.cuda.synchronize()
        expected = module(changed)
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)
