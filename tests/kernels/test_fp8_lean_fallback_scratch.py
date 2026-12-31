# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded staging for the Torch FP8 lean fallback path.

The BF16/FP16 row/tensor lean fallback used to cast the whole ``N x K`` weight,
hold one full ``2M x N`` (or ``M x N``) FP32 product and several full
``M x N`` FP64 restore, scale and bias planes.  Decode-sized batches now cast
and GEMM bounded output-column tiles; larger batches keep the full output
width and chunk rows while bounding the FP64 epilogue under its own budget.
These tests pin the tile policy, the peak transient memory bound, FP64-oracle
parity across tile and chunk boundaries, and bias gradients through the
staged output.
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
    else:
        scale_tensor = torch.full((out_features,), scale, dtype=torch.float32)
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


def _normalized_rms(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual = actual.to(torch.float64)
    expected = expected.to(torch.float64)
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-30)).item()


def _force_full_staging(monkeypatch) -> None:
    """Restore whole-plane staging for the baseline arm."""

    monkeypatch.setattr(
        fp8_module, "_lean_tile_columns", lambda *args, **kwargs: args[0]
    )
    big = 1 << 60
    monkeypatch.setattr(
        fp8_module, "_FP8_LEAN_FALLBACK_CHUNK_BYTES", big, raising=False
    )
    monkeypatch.setattr(
        fp8_module, "_FP8_LEAN_FALLBACK_MIN_CHUNK_ROWS", 1 << 30, raising=False
    )
    monkeypatch.setattr(
        fp8_module, "_FP8_LEAN_FALLBACK_EPILOGUE_BYTES", big, raising=False
    )
    monkeypatch.setattr(
        fp8_module, "_FP8_LEAN_FALLBACK_FULL_BYTES", big, raising=False
    )


def _force_bounded_staging(monkeypatch) -> None:
    """Split the tiny test fixtures into several tiles and row chunks."""

    monkeypatch.setattr(
        fp8_module, "_FP8_LEAN_TILE_SMALL_ROW_BYTES", 1, raising=False
    )
    monkeypatch.setattr(
        fp8_module, "_FP8_LEAN_CODE_SMALL_ROW_BYTES", 1, raising=False
    )
    monkeypatch.setattr(
        fp8_module, "_FP8_LEAN_FALLBACK_CHUNK_BYTES", 1, raising=False
    )
    monkeypatch.setattr(
        fp8_module, "_FP8_LEAN_FALLBACK_MIN_CHUNK_ROWS", 8, raising=False
    )
    monkeypatch.setattr(
        fp8_module, "_FP8_LEAN_FALLBACK_EPILOGUE_BYTES", 4096, raising=False
    )
    monkeypatch.setattr(
        fp8_module, "_FP8_LEAN_FALLBACK_FULL_BYTES", 1, raising=False
    )


def test_fp8_lean_fallback_tile_policy_accounts_for_two_part_rows():
    helper = fp8_module._lean_tile_columns
    small = fp8_module._FP8_LEAN_TILE_SMALL_ROW_BYTES
    small_code = fp8_module._FP8_LEAN_CODE_SMALL_ROW_BYTES
    assert helper(14336, 4096, 1, small, small_code, product_rows=2) == 4096
    assert helper(4096, 14336, 16, small, small_code, product_rows=32) == 1024
    assert helper(14336, 4096, 2048, small, small_code) == 2048
    assert helper(14336, 4096, 2048, small, small_code, product_rows=4096) == 1024


@_CUDA
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"]
)
@pytest.mark.parametrize("rows", [1, 2048], ids=["decode", "prefill"])
def test_fp8_lean_fallback_bounds_peak_scratch(monkeypatch, dtype, rows):
    out_features, in_features = 14336, 4096
    module = _make_kernel(out_features, in_features)
    x = torch.ones((rows, in_features), dtype=dtype, device="cuda")
    if dtype == torch.bfloat16:
        monkeypatch.setattr(
            fp8_module, "fp8_lean_epilogue_supported", lambda *_: False
        )

    with monkeypatch.context() as patch:
        _force_full_staging(patch)
        with torch.inference_mode():
            baseline = module(x)
        base_peak = _peak_cuda_mib(lambda: module(x))

    with torch.inference_mode():
        bounded = module(x)
    bounded_peak = _peak_cuda_mib(lambda: module(x))

    expected = torch.full_like(bounded, in_features / 128.0)
    torch.testing.assert_close(bounded, expected, rtol=0, atol=0)
    torch.testing.assert_close(bounded, baseline, rtol=0, atol=0)
    assert bounded_peak < base_peak * 0.9, (
        f"bounded peak {bounded_peak:.2f} MiB vs full {base_peak:.2f} MiB"
    )
    limit = 96.0 if rows == 1 else 320.0
    assert bounded_peak < limit * _MIB, (
        f"bounded peak {bounded_peak:.2f} MiB exceeds {limit:.0f} MiB"
    )


@_CUDA
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"]
)
@pytest.mark.parametrize("method", ["row", "tensor"])
@pytest.mark.parametrize("semantics", ["inverse", "multiplier"])
@pytest.mark.parametrize("with_bias", [False, True], ids=["plain", "bias"])
@pytest.mark.parametrize("rows", [8, 64], ids=["decode", "prefill"])
def test_fp8_lean_fallback_tiled_chunked_matches_fp64_oracle(
    monkeypatch, dtype, method, semantics, with_bias, rows
):
    out_features, in_features = 256, 128
    generator = torch.Generator(device="cuda").manual_seed(17)
    codes = torch.rand(
        (out_features, in_features), generator=generator, device="cuda"
    )
    codes = (codes * 2.0 - 1.0).to(torch.float8_e4m3fn)
    scale = torch.linspace(
        1.0, 2.0, out_features, dtype=torch.float32, device="cuda"
    )
    if method == "tensor":
        scale = scale[:1]
    bias = (
        torch.linspace(-0.5, 0.5, out_features, dtype=torch.float32, device="cuda")
        if with_bias
        else None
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
        (rows, in_features), generator=generator, dtype=dtype, device="cuda"
    )
    if dtype == torch.bfloat16:
        x[0, :4] = torch.tensor(
            [2.0**119, 2.0**-100, 1.0, -(2.0**120)],
            dtype=dtype,
            device="cuda",
        )

    if dtype == torch.bfloat16:
        monkeypatch.setattr(
            fp8_module, "fp8_lean_epilogue_supported", lambda *_: False
        )
    _force_bounded_staging(monkeypatch)

    with torch.inference_mode():
        actual = module(x)

    weight64 = codes.to(torch.float64)
    scale64 = scale.to(torch.float64)
    if method == "row":
        scale64 = scale64.view(-1, 1)
    decoded = weight64 / scale64 if semantics == "inverse" else weight64 * scale64
    expected = x.to(torch.float64) @ decoded.t()
    if bias is not None:
        expected = expected + bias.to(torch.float64)
    expected = expected.to(dtype)

    assert actual.dtype == dtype
    assert actual.shape == (rows, out_features)
    assert _normalized_rms(actual, expected) <= 2e-3
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@_CUDA
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"]
)
@pytest.mark.parametrize("rows", [8, 64], ids=["decode", "prefill"])
def test_fp8_lean_fallback_tiling_is_bitwise_equal_on_exact_fixture(
    monkeypatch, dtype, rows
):
    out_features, in_features = 256, 128
    codes = torch.zeros((out_features, in_features), dtype=torch.float32)
    codes[:, :4] = torch.tensor([2.0, -1.0, 4.0, 1.0])
    codes[128:, 4:8] = torch.tensor([1.0, -2.0, 4.0, -1.0])
    scale = torch.full((out_features,), 4.0, dtype=torch.float32, device="cuda")
    bias = torch.linspace(-1.0, 1.0, out_features, device="cuda")
    module = _make_kernel(
        out_features,
        in_features,
        scale=scale,
        codes=codes,
        bias=bias,
    )
    x = torch.zeros((rows, in_features), dtype=dtype, device="cuda")
    x[:, :4] = torch.tensor([1.0, -2.0, 0.5, 4.0], dtype=dtype, device="cuda")
    if dtype == torch.bfloat16:
        x[0, 4:8] = torch.tensor(
            [2.0**119, 2.0**-100, 1.0, -(2.0**120)],
            dtype=dtype,
            device="cuda",
        )
        monkeypatch.setattr(
            fp8_module, "fp8_lean_epilogue_supported", lambda *_: False
        )

    with monkeypatch.context() as patch:
        _force_full_staging(patch)
        with torch.inference_mode():
            baseline = module(x)

    _force_bounded_staging(monkeypatch)
    with torch.inference_mode():
        bounded = module(x)

    assert torch.equal(bounded, baseline)


@_CUDA
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"]
)
def test_fp8_lean_fallback_row_chunks_preserve_bias_gradient(monkeypatch, dtype):
    out_features, in_features, rows = 128, 64, 64
    module = _make_kernel(
        out_features, in_features, bias=torch.zeros(out_features)
    )
    module.bias.requires_grad_()
    if dtype == torch.bfloat16:
        monkeypatch.setattr(
            fp8_module, "fp8_lean_epilogue_supported", lambda *_: False
        )
    _force_bounded_staging(monkeypatch)

    x = torch.ones((rows, in_features), dtype=dtype, device="cuda")
    output = module(x)
    output.float().sum().backward()

    expected = torch.full(
        (out_features,), float(rows), dtype=torch.float32, device="cuda"
    )
    torch.testing.assert_close(module.bias.grad, expected, rtol=0, atol=0)
    assert x.grad is None


@_CUDA
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"]
)
def test_fp8_lean_fallback_chunked_path_is_fullgraph_compilable(
    monkeypatch, dtype
):
    out_features, in_features, rows = 128, 64, 24
    module = _make_kernel(
        out_features, in_features, bias=torch.zeros(out_features)
    )
    if dtype == torch.bfloat16:
        monkeypatch.setattr(
            fp8_module, "fp8_lean_epilogue_supported", lambda *_: False
        )
    _force_bounded_staging(monkeypatch)
    monkeypatch.setattr(
        fp8_module, "_FP8_LEAN_FALLBACK_EPILOGUE_BYTES", 16384, raising=False
    )

    x = torch.randn((rows, in_features), dtype=dtype, device="cuda")
    with torch.inference_mode():
        eager = module(x)
    compiled = torch.compile(module, fullgraph=True, backend="eager")
    with torch.inference_mode():
        actual = compiled(x)

    torch.testing.assert_close(actual, eager, rtol=0, atol=0)
