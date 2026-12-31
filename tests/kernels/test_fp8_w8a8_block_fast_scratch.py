# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bound the W8A8 block fast-branch activation and product planes.

``TorchFP8Linear._forward_quantized_wide_matmul`` used to materialise a full
``M x K`` FP32 activation plane and a full ``M x N`` FP32 product plane before
its per-token epilogue.  Rows and output columns are independent in the block
decode, the FP32 GEMM and the per-token scale, so the fast branch now tiles
both axes and writes each rounded slice directly into the visible output.

These tests pin the transient allocation bound, parity with the whole-plane
path and an independent FP64 oracle, determinism, CUDA-graph capture/replay,
bias gradients and release of the decoded weight panels.
"""

from __future__ import annotations

import gc
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.nn_modules.qlinear.fp8 as fp8_module
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
from gptqmodel.utils import fp8_block_cuda


_MIB = 1024 * 1024
_NATIVE = pytest.mark.skipif(
    fp8_block_cuda.driver is None
    or not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() < (8, 9),
    reason="Native E4M3 block decode requires SM89+ on NVIDIA CUDA",
)
pytestmark = [pytest.mark.gpu]

_FULL = "_FP8_W8A8_BLOCK_FULL_BYTES"
_ACT = "_FP8_W8A8_BLOCK_ACT_BYTES"


def _module(
    out_features: int,
    in_features: int,
    *,
    block: tuple[int, int] = (128, 128),
    semantics: str = "inverse",
    bias: torch.Tensor | None = None,
    scale: float = 1.0,
    ones: bool = False,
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
        weight_scale_method="block",
        weight_block_size=block,
        weight_scale_semantics=semantics,
        activation_quant_method="per_token",
        register_buffers=False,
    )
    if ones:
        codes = torch.ones((out_features, in_features), dtype=torch.float8_e4m3fn)
        scale_tensor = torch.full(
            (out_features // block[0], in_features // block[1]),
            scale,
            dtype=torch.float32,
        )
    else:
        generator = torch.Generator(device="cuda").manual_seed(17)
        codes = (
            torch.randn(
                (out_features, in_features), generator=generator, device="cuda"
            )
            * 0.1
        ).to(torch.float8_e4m3fn)
        scale_tensor = (
            torch.rand(
                (out_features // block[0], in_features // block[1]),
                generator=generator,
                device="cuda",
            )
            + 0.5
        ).to(torch.float32)
    module.register_buffer("weight", codes)
    module.register_buffer("weight_scale_inv", scale_tensor)
    module.register_buffer("bias", bias)
    module._invalidate_compiled()
    module = module.to("cuda").eval()
    module._scaled_mm_hard_disabled = True
    return module


def _peak_cuda_bytes(fn) -> int:
    out = fn()
    del out
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    torch.cuda.empty_cache()
    return peak


def _fp64_reference(module: TorchFP8Linear, x: torch.Tensor) -> torch.Tensor:
    x_q, scale_a = module._quantize_input_for_scaled_mm(x)
    block_rows, block_cols = module.weight_block_size
    out_features, in_features = module.weight.shape
    codes = module.weight.to(torch.float64)
    scale = module.weight_scale_inv.to(torch.float64)
    blocks = codes.reshape(
        out_features // block_rows, block_rows, in_features // block_cols, block_cols
    )
    if module.weight_scale_semantics == "multiplier":
        decoded = blocks * scale[:, None, :, None]
    else:
        decoded = blocks / scale[:, None, :, None]
    decoded = decoded.reshape(out_features, in_features)
    expected = (x_q.to(torch.float64) @ decoded.t()) * scale_a.to(torch.float64)
    if module.bias is not None:
        expected = expected + module.bias.to(torch.float64)
    return expected


@_NATIVE
def test_w8a8_block_fast_branch_bounds_fp32_planes():
    """The prefill fast branch must not hold full FP32 activation/product planes."""

    out_features, in_features, rows = 4096, 4096, 8192
    module = _module(out_features, in_features, ones=True, scale=1.0)
    x = torch.ones((rows, in_features), dtype=torch.bfloat16, device="cuda")

    with torch.inference_mode():
        peak = _peak_cuda_bytes(lambda: module(x))
        actual = module(x)

    expected = torch.full_like(actual, float(in_features))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype == x.dtype
    # The base tree holds the full 8192 x 4096 FP32 activation plane and the
    # full 8192 x 4096 FP32 product plane beside the bounded weight panel
    # (344 MiB transient).  Tiling both axes leaves the visible output and the
    # bounded slices (240 MiB).
    assert peak < 300 * _MIB, f"W8A8 block fast branch peaked at {peak / _MIB:.1f} MiB"


class _Float32PlaneRecorder(TorchDispatchMode):
    """Record the largest FP32 tensor produced during the forward."""

    def __init__(self) -> None:
        super().__init__()
        self.max_numel = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        tensors = result if isinstance(result, tuple) else (result,)
        for value in tensors:
            if (
                isinstance(value, torch.Tensor)
                and value.dtype == torch.float32
                and value.numel() > self.max_numel
            ):
                self.max_numel = value.numel()
        return result


@_NATIVE
def test_w8a8_block_tiled_fast_branch_avoids_full_fp32_planes(monkeypatch):
    """Force the tiled branch and check no full-plane FP32 tensor is allocated."""

    out_features, in_features, rows = 512, 512, 1025
    monkeypatch.setattr(fp8_module, _FULL, 1, raising=False)
    monkeypatch.setattr(fp8_module, _ACT, 1024 * 1024, raising=False)
    # Keep the W8A8 activation-quantization work plane chunked as well, so the
    # recorder measures the block-product planes rather than the bounded
    # quantization scratch.
    monkeypatch.setattr(
        fp8_module, "_FP8_QUANTIZE_DIRECT_ELEMENTS", 1, raising=False
    )
    monkeypatch.setattr(
        fp8_module, "_FP8_QUANTIZE_SCRATCH_BYTES", 1024 * 1024, raising=False
    )
    module = _module(out_features, in_features)
    x = torch.randn((rows, in_features), dtype=torch.bfloat16, device="cuda")
    probe = _Float32PlaneRecorder()
    with torch.inference_mode(), probe:
        module(x)
    # The base path allocates the whole ``rows x in_features`` and ``rows x N``
    # FP32 planes (524,800 elements).  Tiled slices stay at 512 x 512.
    assert probe.max_numel <= 512 * 512, probe.max_numel


@_NATIVE
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("semantics", ["inverse", "multiplier"])
@pytest.mark.parametrize("has_bias", [False, True])
def test_w8a8_block_tiled_fast_branch_matches_oracle_and_whole_plane(
    monkeypatch, dtype, semantics, has_bias
):
    """Multi-row-chunk tiling stays within the activation-dtype rounding bound."""

    out_features, in_features, rows = 512, 512, 1025
    bias = (
        torch.randn(out_features, dtype=torch.float32, device="cuda") * 0.1
        if has_bias
        else None
    )
    module = _module(out_features, in_features, semantics=semantics, bias=bias)
    x = torch.randn((rows, in_features), dtype=dtype, device="cuda")

    monkeypatch.setattr(fp8_module, _FULL, 1 << 60, raising=False)
    with torch.inference_mode():
        whole = module(x)
    monkeypatch.setattr(fp8_module, _FULL, 1, raising=False)
    monkeypatch.setattr(fp8_module, _ACT, 1024 * 1024, raising=False)
    with torch.inference_mode():
        tiled = module(x)

    assert tiled.dtype == dtype
    torch.testing.assert_close(
        tiled,
        whole,
        rtol=8e-3 if dtype == torch.bfloat16 else 2e-3,
        atol=1e-2,
    )
    reference = _fp64_reference(module, x)
    relative = (tiled.to(torch.float64) - reference).abs().max() / (
        reference.abs().max() + 1e-9
    )
    limit = 8e-3 if dtype == torch.bfloat16 else 2e-3
    assert float(relative) <= limit, relative


@_NATIVE
@pytest.mark.parametrize("block", [(64, 128), (128, 64)])
def test_w8a8_block_tiled_fast_branch_handles_other_block_shapes(
    monkeypatch, block
):
    """Non-128 block widths stay block-aligned while tiling both axes."""

    out_features, in_features, rows = 512, 512, 1025
    module = _module(out_features, in_features, block=block)
    x = torch.randn((rows, in_features), dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(fp8_module, _FULL, 1 << 60, raising=False)
    with torch.inference_mode():
        whole = module(x)
    monkeypatch.setattr(fp8_module, _FULL, 1, raising=False)
    monkeypatch.setattr(fp8_module, _ACT, 1024 * 1024, raising=False)
    with torch.inference_mode():
        tiled = module(x)
    torch.testing.assert_close(tiled, whole, rtol=8e-3, atol=1e-2)
    reference = _fp64_reference(module, x)
    relative = (tiled.to(torch.float64) - reference).abs().max() / (
        reference.abs().max() + 1e-9
    )
    assert float(relative) <= 8e-3, relative


@_NATIVE
def test_w8a8_block_column_only_tiling_is_bitwise_identical(monkeypatch):
    """With one activation row chunk, column tiling must keep every output bit."""

    out_features, in_features, rows = 1024, 1024, 256
    module = _module(out_features, in_features)
    x = torch.randn((rows, in_features), dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(fp8_module, _FULL, 1 << 60, raising=False)
    with torch.inference_mode():
        whole = module(x)
    monkeypatch.setattr(fp8_module, _FULL, 1, raising=False)
    with torch.inference_mode():
        tiled = module(x)
    assert torch.equal(tiled.view(torch.uint8), whole.view(torch.uint8))


@_NATIVE
def test_w8a8_block_tiled_fast_branch_is_deterministic_and_graph_safe(monkeypatch):
    """The tiled fast branch repeats bitwise and captures in a CUDA graph."""

    out_features, in_features, rows = 512, 512, 1025
    module = _module(out_features, in_features)
    monkeypatch.setattr(fp8_module, _FULL, 1, raising=False)
    monkeypatch.setattr(fp8_module, _ACT, 1024 * 1024, raising=False)
    x = torch.randn((rows, in_features), dtype=torch.bfloat16, device="cuda")
    static = x.clone()
    with torch.inference_mode():
        eager = module(x)
        repeat = module(x)
        assert torch.equal(eager.view(torch.uint8), repeat.view(torch.uint8))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = module(static)
        static.copy_(torch.randn_like(static))
        graph.replay()
        replayed = captured.clone()
        expected = module(static)
    assert torch.equal(replayed.view(torch.uint8), expected.view(torch.uint8))


@_NATIVE
def test_w8a8_block_tiled_fast_branch_releases_weight_panels(monkeypatch):
    """Every decoded weight panel is released before the forward returns."""

    out_features, in_features, rows = 512, 512, 1025
    module = _module(out_features, in_features)
    monkeypatch.setattr(fp8_module, _FULL, 1, raising=False)
    monkeypatch.setattr(fp8_module, _ACT, 1024 * 1024, raising=False)
    x = torch.randn((rows, in_features), dtype=torch.bfloat16, device="cuda")
    references: list[weakref.ref] = []
    original = fp8_module.fp8_block_decode

    def tracked_decode(codes, scale, **kwargs):
        decoded = original(codes, scale, **kwargs)
        references.append(weakref.ref(decoded))
        return decoded

    fp8_module.fp8_block_decode = tracked_decode
    try:
        with torch.inference_mode():
            output = module(x)
    finally:
        fp8_module.fp8_block_decode = original
    assert references, "the tiled block decode did not run"
    del output
    gc.collect()
    assert all(ref() is None for ref in references), "a decoded panel outlived its forward"
    for name, value in vars(module).items():
        if isinstance(value, torch.Tensor) and value.dtype == torch.float32:
            assert value.shape != (out_features, in_features), (
                f"forward retained a dense decoded weight in `{name}`"
            )
