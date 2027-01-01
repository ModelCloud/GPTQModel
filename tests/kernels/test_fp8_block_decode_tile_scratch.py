# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded output-column tiles for the FP8 block-scale single-pass decode.

``_forward_block_decode`` used to materialise the full ``[out, in]`` decoded
weight in the activation dtype and then hold its FP32 GEMM product beside it.
Output columns are independent in the reduction, so the decode now releases a
bounded panel after each GEMM.  These tests pin the tile policy, the peak
transient memory bound, independent FP64-oracle parity, W8A8 use, per-tile
BF16 repair, CUDA-graph replay, and the differentiable branch.
"""

from __future__ import annotations

import gc
import weakref

import pytest
import torch

import gptqmodel.nn_modules.qlinear.fp8 as fp8_module
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear


_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required"
)
_MIB = 1024 * 1024
_BUDGET = 80 * _MIB


def _decode_dtype():
    if torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("native FP8 block decode requires NVIDIA SM80 or newer")
    return torch.float8_e4m3fn if torch.cuda.get_device_capability() >= (8, 9) else torch.float8_e5m2


def _make_kernel(
    out_features: int,
    in_features: int,
    *,
    codes: torch.Tensor | None = None,
    scale: torch.Tensor | float = 1.0,
    bias: torch.Tensor | None = None,
    semantics: str = "inverse",
    per_token: bool = False,
) -> TorchFP8Linear:
    module = TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias is not None,
        format=str(_decode_dtype()).removeprefix("torch."),
        weight_scale_method="block",
        weight_block_size=(128, 128),
        weight_scale_semantics=semantics,
        activation_quant_method="per_token" if per_token else "none",
        register_buffers=False,
    )
    if codes is None:
        codes = torch.ones((out_features, in_features), dtype=torch.float32)
    module.register_buffer("weight", codes.to(_decode_dtype()))
    if isinstance(scale, torch.Tensor):
        scale_tensor = scale.to(torch.float32)
    else:
        scale_tensor = torch.full(
            (out_features // 128, in_features // 128),
            scale,
            dtype=torch.float32,
        )
    module.register_buffer("weight_scale_inv", scale_tensor)
    module.register_buffer(
        "bias", None if bias is None else bias.to(torch.float32)
    )
    module._invalidate_compiled()
    module = module.to("cuda").eval()
    if per_token:
        module._scaled_mm_hard_disabled = True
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


def _decode_calls(monkeypatch) -> list[int]:
    calls: list[int] = []
    original = fp8_module.fp8_block_decode

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(fp8_module, "fp8_block_decode", counted)
    return calls


def test_fp8_block_decode_tile_policy_keeps_block_aligned_budgeted_panels():
    helper = getattr(fp8_module, "_block_decode_tile_columns", None)
    assert helper is not None, "the block decode path must expose its tile policy"

    # The full 4096-wide BF16 panel and its FP32 product fit the 80 MiB budget.
    assert helper(4096, 4096, 512, torch.bfloat16, 128) == 4096
    # Wider projections split on the measured 5120-column leading panel.
    assert helper(8192, 4096, 1024, torch.bfloat16, 128) == 5120
    assert helper(14336, 4096, 2048, torch.bfloat16, 128) == 5120
    # FP32 activations double the decoded panel and choose the next width down.
    assert helper(8192, 4096, 128, torch.float32, 128) == 4096
    # Non-power-of-two block rows still produce a block-aligned fallback width.
    assert helper(14336, 4096, 2048, torch.bfloat16, 96) == 4032
    # A tiny budget never drops below one block row.
    assert helper(4096, 4096, 2048, torch.bfloat16, 128, 1) == 128


@_CUDA
def test_fp8_block_decode_tiled_path_bounds_peak_scratch(monkeypatch):
    out_features, in_features, rows = 8192, 4096, 1024
    module = _make_kernel(out_features, in_features, scale=128.0)
    x = torch.ones((rows, in_features), dtype=torch.bfloat16, device="cuda")
    calls = _decode_calls(monkeypatch)

    # Same-commit baseline: disable the tile selection so the original
    # whole-weight single GEMM runs.
    monkeypatch.setattr(
        fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", 1 << 60, raising=False
    )
    with torch.inference_mode():
        full = module(x)
    full_peak = _peak_cuda_mib(lambda: module(x))

    monkeypatch.setattr(
        fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", _BUDGET, raising=False
    )
    calls.clear()
    with torch.inference_mode():
        tiled = module(x)
    assert len(calls) >= 2, (
        "the wide block decode did not split its output columns into bounded panels"
    )
    tiled_peak = _peak_cuda_mib(lambda: module(x))

    expected = torch.full_like(tiled, in_features / 128.0)
    torch.testing.assert_close(tiled, expected, rtol=0, atol=0)
    torch.testing.assert_close(tiled, full, rtol=0, atol=0)
    # The old path held the whole 64 MiB BF16 panel and its 32 MiB FP32 product.
    assert tiled_peak < full_peak * 0.9, (
        f"tiled peak {tiled_peak:.2f} MiB vs full {full_peak:.2f} MiB"
    )
    assert tiled_peak < full_peak - 16.0, (
        f"tiled peak {tiled_peak:.2f} MiB did not beat full {full_peak:.2f} MiB"
    )


@_CUDA
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("semantics", ["inverse", "multiplier"])
@pytest.mark.parametrize("with_bias", [False, True], ids=["plain", "bias"])
def test_fp8_block_decode_tiled_path_matches_fp64_oracle(
    monkeypatch, dtype, semantics, with_bias
):
    out_features, in_features, rows = 1024, 512, 257
    generator = torch.Generator(device="cuda").manual_seed(17)
    codes = (
        torch.rand(
            (out_features, in_features),
            generator=generator,
            device="cuda",
        )
        * 2.0
        - 1.0
    ).to(_decode_dtype())
    scale = (
        torch.rand(
            (out_features // 128, in_features // 128),
            generator=generator,
            device="cuda",
        )
        + 0.5
    )
    # E5M2's full range only fits FP16 after scaling by at most ~1.14.
    # Keep the range guard eligible for both scale conventions.
    if codes.dtype == torch.float8_e5m2 and dtype == torch.float16:
        scale = scale * 0.2 + 0.8
    bias = (
        torch.rand(out_features, generator=generator, device="cuda") - 0.5
        if with_bias
        else None
    )
    module = _make_kernel(
        out_features,
        in_features,
        codes=codes,
        scale=scale,
        bias=bias,
        semantics=semantics,
    )
    x = torch.randn(
        (rows, in_features),
        generator=generator,
        device="cuda",
        dtype=dtype,
    )
    calls = _decode_calls(monkeypatch)
    monkeypatch.setattr(
        fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", _MIB, raising=False
    )

    with torch.inference_mode():
        actual = module(x)
    assert len(calls) >= 2
    assert actual.dtype == dtype

    weight64 = module.weight.to(torch.float64)
    scale64 = module.weight_scale_inv.to(torch.float64)
    blocks = weight64.reshape(
        out_features // 128, 128, in_features // 128, 128
    )
    if semantics == "inverse":
        decoded = blocks / scale64[:, None, :, None]
    else:
        decoded = blocks * scale64[:, None, :, None]
    expected = x.to(torch.float64) @ decoded.reshape(
        out_features, in_features
    ).t()
    if bias is not None:
        expected = expected + bias.to(torch.float64)

    limit = 2e-3 if dtype == torch.float16 else 8e-3
    relative = (
        (actual.to(torch.float64) - expected).abs().max() / expected.abs().max()
    )
    assert float(relative) <= limit


@_CUDA
def test_fp8_block_decode_tiled_w8a8_bounds_scratch_and_matches_oracle(
    monkeypatch,
):
    out_features, in_features, rows = 8192, 4096, 128
    generator = torch.Generator(device="cuda").manual_seed(19)
    codes = (
        torch.rand(
            (out_features, in_features),
            generator=generator,
            device="cuda",
        )
        * 2.0
        + 0.5
    ).to(_decode_dtype())
    scale = (
        torch.rand(
            (out_features // 128, in_features // 128),
            generator=generator,
            device="cuda",
        )
        + 0.5
    )
    module = _make_kernel(
        out_features, in_features, codes=codes, scale=scale, per_token=True
    )
    x = torch.randn(
        (rows, in_features),
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )
    calls = _decode_calls(monkeypatch)

    monkeypatch.setattr(
        fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", 1 << 60, raising=False
    )
    full_peak = _peak_cuda_mib(lambda: module(x))

    monkeypatch.setattr(
        fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", _BUDGET, raising=False
    )
    calls.clear()
    with torch.inference_mode():
        actual = module(x)
        x_q, scale_a = module._quantize_input_for_scaled_mm(x)
    assert len(calls) >= 2
    tiled_peak = _peak_cuda_mib(lambda: module(x))

    weight64 = module.weight.to(torch.float64)
    scale64 = module.weight_scale_inv.to(torch.float64)
    decoded = (
        weight64.reshape(
            out_features // 128, 128, in_features // 128, 128
        )
        / scale64[:, None, :, None]
    ).reshape(out_features, in_features)
    expected = (
        x_q.to(torch.float64) @ decoded.t()
    ) * scale_a.to(torch.float64)
    expected = expected.to(torch.bfloat16)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    assert tiled_peak < full_peak * 0.8, (
        f"tiled W8A8 peak {tiled_peak:.2f} MiB vs full {full_peak:.2f} MiB"
    )
    assert tiled_peak < full_peak - 16.0, (
        f"tiled W8A8 peak {tiled_peak:.2f} MiB did not beat full {full_peak:.2f} MiB"
    )


@_CUDA
def test_fp8_block_decode_tiled_bf16_repairs_each_panel(monkeypatch):
    out_features, in_features, rows = 1024, 256, 129
    codes = torch.zeros((out_features, in_features), dtype=torch.float32)
    codes[:, 0] = 8.0
    codes[:, 128] = -8.0
    bias = torch.ones(out_features, dtype=torch.float32)
    module = _make_kernel(
        out_features, in_features, codes=codes, scale=1.0, bias=bias
    )
    x = torch.zeros((rows, in_features), dtype=torch.bfloat16, device="cuda")
    x[0, 0] = x[0, 128] = 2.0**127
    x[1, 0] = x[1, 128] = 1.0
    calls = _decode_calls(monkeypatch)
    monkeypatch.setattr(
        fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", 256 * 1024, raising=False
    )

    with torch.inference_mode():
        actual = module(x)
    assert len(calls) >= 2
    expected = torch.ones_like(actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@_CUDA
def test_fp8_block_decode_tiled_path_is_cuda_graph_capturable(monkeypatch):
    out_features, in_features, rows = 1024, 512, 257
    module = _make_kernel(out_features, in_features, scale=128.0)
    monkeypatch.setattr(
        fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", _MIB, raising=False
    )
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


@_CUDA
def test_fp8_block_decode_keeps_no_tiled_panel_after_forward(monkeypatch):
    out_features, in_features = 1024, 512
    module = _make_kernel(out_features, in_features, scale=128.0)
    x = torch.ones((257, in_features), dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(
        fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", _MIB, raising=False
    )
    references: list[weakref.ref] = []
    original = fp8_module.fp8_block_decode

    def tracked_decode(codes, scale, **kwargs):
        decoded = original(codes, scale, **kwargs)
        references.append(weakref.ref(decoded))
        return decoded

    monkeypatch.setattr(fp8_module, "fp8_block_decode", tracked_decode)
    with torch.inference_mode():
        output = module(x)
    assert len(references) >= 2
    del output
    gc.collect()
    assert all(ref() is None for ref in references), (
        "a decoded output-column panel outlived its forward"
    )


@_CUDA
def test_fp8_block_tiled_grad_path_matches_full_panel(monkeypatch):
    out_features, in_features, rows = 1024, 512, 257
    module = _make_kernel(
        out_features, in_features, scale=128.0, bias=torch.ones(out_features)
    )
    module.bias.requires_grad_(True)

    def run(budget: int):
        monkeypatch.setattr(
            fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", budget, raising=False
        )
        x = torch.ones(
            (rows, in_features),
            dtype=torch.bfloat16,
            device="cuda",
            requires_grad=True,
        )
        module.zero_grad(set_to_none=True)
        output = module(x)
        loss = output.float().sum()
        grad_x, grad_bias = torch.autograd.grad(loss, (x, module.bias))
        return output.detach(), grad_x, grad_bias

    tiled = run(_MIB)
    full = run(1 << 60)
    for actual, expected in zip(tiled, full):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
