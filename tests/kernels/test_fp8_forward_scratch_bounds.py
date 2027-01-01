# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bound transient FP8 decode, wide-fallback and lean-prescale scratch.

The FP8 Torch forward paths used to build full-plane temporaries:

* ``_dequantize_native`` / ``_dequantize_cpu`` decoded the whole ``N x K``
  weight in FP32, made a second contiguous transpose copy, and expanded a
  compact block-scale grid into a full ``N x K`` FP32 plane for non-divisible
  checkpoint blocks;
* ``_forward_wide_matmul`` and the block W8A8 FP64 fallback held full
  ``N x K`` FP32 and FP64 weight planes;
* ``_prescale_lean_activations`` held magnitude, mask and two full part planes
  beside the concatenated two-part operand.

These tests pin bounded transient scratch (on CPU and CUDA), exact chunked
decode and wide-fallback results against independent Torch oracles, and the
dispatch boundaries that select the chunked paths.
"""

from __future__ import annotations

import gc
import sys
import threading
import time
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.nn_modules.qlinear.fp8 as fp8_module
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear


_MIB = 1024 * 1024
_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
_LINUX = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="RSS sampling requires /proc"
)


def _kernel(
    out_features: int,
    in_features: int,
    *,
    method: str = "row",
    block: tuple[int, int] | None = None,
    semantics: str = "inverse",
    scale: float | torch.Tensor = 1.0,
    codes: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    activation_quant_method: str = "none",
    weight_dtype: torch.dtype = torch.float8_e4m3fn,
) -> TorchFP8Linear:
    module = TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias is not None,
        format=str(weight_dtype).removeprefix("torch."),
        weight_scale_method=method,
        weight_block_size=block,
        weight_scale_semantics=semantics,
        activation_quant_method=activation_quant_method,
        register_buffers=False,
    )
    if codes is None:
        codes = torch.ones((out_features, in_features), dtype=torch.float32)
    module.register_buffer("weight", codes.to(weight_dtype))
    if isinstance(scale, torch.Tensor):
        scale_tensor = scale.to(torch.float32)
    elif method == "tensor":
        scale_tensor = torch.full((), scale, dtype=torch.float32)
    elif method == "row":
        scale_tensor = torch.full((out_features,), scale, dtype=torch.float32)
    else:
        block_rows, block_cols = block
        scale_tensor = torch.full(
            (
                (out_features + block_rows - 1) // block_rows,
                (in_features + block_cols - 1) // block_cols,
            ),
            scale,
            dtype=torch.float32,
        )
    module.register_buffer("weight_scale_inv", scale_tensor)
    module.register_buffer(
        "bias", None if bias is None else bias.to(torch.float32)
    )
    module._invalidate_compiled()
    return module.eval()


def _rss_bytes() -> int:
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS missing from /proc/self/status")


def _peak_cpu_bytes(fn) -> int:
    out = fn()
    del out
    gc.collect()
    peak = [0]
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            peak[0] = max(peak[0], _rss_bytes())
            time.sleep(0.001)

    baseline = _rss_bytes()
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        out = fn()
        del out
        gc.collect()
    finally:
        stop.set()
        sampler.join(timeout=1)
    return peak[0] - baseline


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


def _expanded_scale(module: TorchFP8Linear, *, dtype: torch.dtype) -> torch.Tensor:
    scale = module.weight_scale_inv.to(dtype=dtype)
    rows, cols = module.weight.shape
    if module.weight_scale_method == "tensor":
        return scale
    if module.weight_scale_method == "row":
        flat = scale.reshape(-1)
        return flat.view(-1, 1) if flat.numel() == rows else flat.view(1, 1)
    block_rows, block_cols = module.weight_block_size
    expanded = scale.repeat_interleave(block_rows, dim=0)
    expanded = expanded.repeat_interleave(block_cols, dim=1)
    if expanded.shape[0] < rows:
        expanded = torch.cat(
            [expanded, expanded[-1:].expand(rows - expanded.shape[0], -1)], dim=0
        )
    if expanded.shape[1] < cols:
        expanded = torch.cat(
            [expanded, expanded[:, -1:].expand(-1, cols - expanded.shape[1])], dim=1
        )
    return expanded[:rows, :cols]


def _independent_decode(module: TorchFP8Linear, dtype: torch.dtype) -> torch.Tensor:
    """Plain Torch decode with the same stored semantics, independent of the module."""

    codes = module.weight.to(torch.float32)
    scale = _expanded_scale(module, dtype=torch.float32)
    decoded = (
        codes * scale
        if module.weight_scale_semantics == "multiplier"
        else codes / scale
    )
    return decoded.to(dtype).transpose(0, 1).contiguous()


def _independent_fp64_decode(module: TorchFP8Linear) -> torch.Tensor:
    codes = module.weight.to(torch.float64)
    scale = _expanded_scale(module, dtype=torch.float64)
    return (
        codes * scale
        if module.weight_scale_semantics == "multiplier"
        else codes / scale
    )


def _reference_per_token(
    x: torch.Tensor, fp8_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_max = torch.finfo(fp8_dtype).max
    fp32 = torch.finfo(torch.float32)
    x_work = x.to(torch.float32)
    abs_max = x_work.abs().amax(dim=1, keepdim=True)
    scale_inv = torch.where(
        abs_max > 0,
        (torch.full_like(abs_max, float(fp8_max)) / abs_max.clamp_min(fp32.tiny)).clamp_max(
            fp32.max
        ),
        torch.ones_like(abs_max),
    )
    codes = torch.clamp(x_work * scale_inv, min=-fp8_max, max=fp8_max).to(fp8_dtype)
    return codes, torch.reciprocal(scale_inv).to(torch.float32)


class _CatRecorder(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.cats: list[int] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.cat.default, torch.ops.aten.cat.out):
            self.cats.append(1)
        return func(*args, **(kwargs or {}))


def _chunk_recorder(module: TorchFP8Linear, monkeypatch, name: str) -> list[int]:
    original = getattr(TorchFP8Linear, name, None)
    calls: list[int] = []

    def counted(*args, **kwargs):
        calls.append(1)
        if original is None:
            raise AssertionError(f"chunked helper `{name}` is unavailable")
        return original(module, *args, **kwargs)

    monkeypatch.setattr(module, name, counted, raising=False)
    return calls


# ---------------------------------------------------------------------------
# Chunked decode: parity over dispatch domain, dtypes, shapes and empty inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=_CUDA)],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("method", "block", "semantics", "shape"),
    [
        ("tensor", None, "inverse", (17, 23)),
        ("tensor", None, "multiplier", (17, 23)),
        ("row", None, "inverse", (17, 23)),
        ("row", None, "multiplier", (17, 23)),
        ("block", (8, 8), "inverse", (32, 24)),
        ("block", (8, 8), "multiplier", (37, 29)),
        ("block", (8, 8), "inverse", (37, 29)),
    ],
)
def test_fp8_dequant_chunks_match_independent_reference(
    monkeypatch, device, dtype, method, block, semantics, shape
):
    torch.manual_seed(19)
    rows, cols = shape
    codes = (torch.randn(rows, cols) * 0.25).to(torch.float8_e4m3fn)
    if method == "tensor":
        scale = torch.tensor(1.5, dtype=torch.float32)
    elif method == "row":
        scale = torch.rand(rows, dtype=torch.float32) + 0.5
    else:
        br, bc = block
        shape = ((rows + br - 1) // br, (cols + bc - 1) // bc)
        scale = torch.rand(shape, dtype=torch.float32) + 0.5
    module = _kernel(
        rows,
        cols,
        method=method,
        block=block,
        semantics=semantics,
        scale=scale,
        codes=codes,
    ).to(device)
    # Force several chunks, including partial rows at the tail.
    chunk_bytes = max(1, cols * 8 * 2 + 8)
    monkeypatch.setattr(
        fp8_module, "_FP8_DECODE_SCRATCH_BYTES", chunk_bytes, raising=False
    )
    if device == "cuda" and (
        fp8_module.IS_ROCM or fp8_module.device_supports_native_fp8(module.weight.device)
    ):
        calls = _chunk_recorder(module, monkeypatch, "_decode_weight_chunk")
    else:
        # CUDA devices without native E4M3 also use the CPU LUT decoder.
        calls = []
        original = fp8_module.dequantize_fp8

        def counted(codes, **kwargs):
            calls.append(codes.shape[0])
            return original(codes, **kwargs)

        monkeypatch.setattr(fp8_module, "dequantize_fp8", counted)

    with torch.inference_mode():
        actual = module.dequantize_weight(dtype=dtype)

    expected = _independent_decode(module, dtype).to(device)
    assert actual.dtype == dtype
    assert actual.shape == (cols, rows)
    assert actual.device.type == device
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert len(calls) >= 2, "the bounded decode did not chunk the rows"


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=_CUDA)],
)
@pytest.mark.parametrize("method", ["tensor", "row", "block"])
def test_fp8_dequant_empty_shapes_stay_empty(device, method):
    module = _kernel(
        0 if method != "block" else 0,
        5,
        method=method,
        block=(4, 4) if method == "block" else None,
        scale=torch.ones(
            () if method == "tensor" else ((0,) if method == "row" else (0, 2)),
            dtype=torch.float32,
        ),
        codes=torch.empty((0, 5), dtype=torch.float32),
    ).to(device)
    with torch.inference_mode():
        decoded = module.dequantize_weight(dtype=torch.float16)
    assert decoded.shape == (5, 0)
    assert decoded.dtype == torch.float16
    assert decoded.device.type == device


# ---------------------------------------------------------------------------
# Chunked wide FP64 fallback: parity and defer-scale dispatch boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=_CUDA)],
)
@pytest.mark.parametrize("defer_scale", [False, True])
@pytest.mark.parametrize("method", ["row", "tensor"])
def test_fp8_wide_matmul_chunks_match_fp64_oracle(monkeypatch, device, defer_scale, method):
    torch.manual_seed(31)
    out_features, in_features = 17, 24
    codes = (torch.randn(out_features, in_features) * 0.5).to(torch.float8_e4m3fn)
    if method == "row":
        scale = torch.full((out_features,), 2.0**-20, dtype=torch.float32)
    else:
        scale = torch.full((), 2.0**-20, dtype=torch.float32)
    bias = torch.randn(out_features, dtype=torch.float32) * 0.5
    module = _kernel(
        out_features,
        in_features,
        method=method,
        scale=scale,
        codes=codes,
        bias=bias,
    ).to(device)
    x = (torch.randn(3, in_features, dtype=torch.float32) * 1e-3).to(device)
    # Force one output column per chunk so every boundary is exercised.
    monkeypatch.setattr(fp8_module, "_FP8_WIDE_SCRATCH_BYTES", 1, raising=False)
    calls = _chunk_recorder(module, monkeypatch, "_decode_weight_chunk")

    with torch.inference_mode():
        actual = module._forward_wide_matmul(
            x,
            module.weight,
            module.weight_scale_inv,
            module.bias,
            defer_scale=defer_scale,
        )

    decoded = _independent_fp64_decode(module)
    if defer_scale:
        scale64 = module.weight_scale_inv.to(torch.float64)
        if method == "row":
            scale64 = scale64.reshape(-1)
        output = x.to(torch.float64) @ module.weight.to(torch.float64).t()
        output = output * scale64 if module.weight_scale_semantics == "multiplier" else output / scale64
    else:
        output = x.to(torch.float64) @ decoded.t()
    output = output + module.bias.to(torch.float64)
    expected = output.to(x.dtype).to(device)

    assert actual.dtype == x.dtype
    assert actual.shape == (3, out_features)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    assert len(calls) == out_features, "wide fallback did not chunk output columns"


@pytest.mark.parametrize("defer_scale", [False, True])
def test_fp8_wide_matmul_empty_batch_returns_empty(monkeypatch, defer_scale):
    module = _kernel(7, 5, method="row", scale=2.0**-20)
    x = torch.empty((0, 5), dtype=torch.float16)
    with torch.inference_mode():
        output = module._forward_wide_matmul(
            x, module.weight, module.weight_scale_inv, None, defer_scale=defer_scale
        )
    assert output.shape == (0, 7)
    assert output.dtype == torch.float16


# ---------------------------------------------------------------------------
# Chunked W8A8 block FP64 fallback: oracle parity
# ---------------------------------------------------------------------------


@_CUDA
def test_fp8_w8a8_block_fp64_chunks_match_oracle(monkeypatch):
    torch.manual_seed(43)
    out_features, in_features = 16, 32
    block = (8, 8)
    codes = (torch.randn(out_features, in_features) * 0.25).to(torch.float8_e4m3fn)
    # Tiny enough that the decoded bound exceeds FP32 but the product stays finite.
    scale = torch.full((2, 4), 2.0**-120, dtype=torch.float32)
    module = _kernel(
        out_features,
        in_features,
        method="block",
        block=block,
        scale=scale,
        codes=codes,
        activation_quant_method="per_token",
    ).to("cuda")
    module._scaled_mm_hard_disabled = True
    x = torch.full((4, in_features), 2.0**-100, dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(fp8_module, "_FP8_W8A8_BLOCK_SCRATCH_BYTES", 1, raising=False)
    calls = _chunk_recorder(module, monkeypatch, "_decode_weight_chunk")

    with torch.inference_mode():
        actual = module(x)
        codes_a, scale_a = _reference_per_token(x, module.fp8_dtype)

    decoded = _independent_fp64_decode(module)
    expected = (codes_a.to(torch.float64) @ decoded.t()) * scale_a.to(torch.float64)
    expected = expected.to(torch.bfloat16)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    assert len(calls) == out_features, "block FP64 fallback did not chunk output columns"


# ---------------------------------------------------------------------------
# Lean activation prescale: bounded row chunks and one combined operand
# ---------------------------------------------------------------------------


def test_fp8_prescale_chunks_match_bitwise_and_do_not_concat(monkeypatch):
    module = _kernel(64, 32, method="row", scale=1.0)
    torch.manual_seed(51)
    x = torch.randn((7, 32), dtype=torch.bfloat16)
    x[0] = 0.0
    x[1, :4] = torch.tensor([2.0**127, 2.0**-125, float("inf"), float("nan")], dtype=torch.bfloat16)
    x[2] = 2.0**127
    x[3] = 2.0**-125
    x[4, :4] = torch.tensor([2.0**119, 2.0**-100, 1.0, -2.0**120], dtype=torch.bfloat16)
    monkeypatch.setattr(fp8_module, "_FP8_PRESCALE_SCRATCH_BYTES", 1, raising=False)

    with torch.inference_mode(), _CatRecorder() as recorder:
        combined, restore = module._prescale_lean_activations(x)

    assert recorder.cats == [], "prescale concatenated full part planes instead of one operand"
    assert combined.shape == (2 * x.shape[0], x.shape[1])
    assert combined.dtype == x.dtype
    assert combined.is_contiguous()
    assert restore.shape == (x.shape[0], 1)
    assert restore.dtype == torch.float32

    # Independent formula for the two-part operand and per-row restore factor.
    safe_exponent, min_activation = module._lean_prescale_limits()
    magnitude = x.abs()
    row_max = magnitude.amax(dim=1, keepdim=True).float()
    exponent = (torch.ceil(torch.log2(row_max)) - safe_exponent).clamp_min(0)
    exponent = torch.where(torch.isfinite(row_max), exponent, 0.0)
    expected_restore = torch.exp2(exponent)
    small = (expected_restore > 1) & (magnitude < expected_restore * min_activation)
    expected_large = x.masked_fill(small, 0.0).mul_(
        expected_restore.reciprocal().to(x.dtype)
    )
    expected_small = x.masked_fill(~small, 0.0).mul_(
        fp8_module._LEAN_SMALL_ACTIVATION_BOOST
    )
    expected = torch.cat((expected_large, expected_small), dim=0)
    assert torch.equal(combined.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(restore.view(torch.uint8), expected_restore.view(torch.uint8))


@pytest.mark.parametrize("shape", [(0, 32), (7, 0)])
def test_fp8_prescale_empty_inputs_are_passthrough(shape):
    module = _kernel(64, 32, method="row", scale=1.0)
    x = torch.empty(shape, dtype=torch.bfloat16)
    combined, restore = module._prescale_lean_activations(x)
    assert combined is x
    assert restore is None


# ---------------------------------------------------------------------------
# Peak transient memory: before/after regression gates
# ---------------------------------------------------------------------------


@_LINUX
def test_fp8_dequant_cpu_peak_is_bounded():
    module = _kernel(
        4097, 4097, method="block", block=(128, 128), scale=1.0
    ).eval()
    with torch.inference_mode():
        peak = _peak_cpu_bytes(
            lambda: module.dequantize_weight(dtype=torch.bfloat16)
        )
    # The unbounded path held a full FP32 decode, an expanded FP32 block-scale
    # plane and a second transposed BF16 plane (~196 MiB).
    assert peak < 112 * _MIB, f"CPU FP8 decode peaked at {peak / _MIB:.1f} MiB"


@_CUDA
def test_fp8_dequant_cuda_peak_is_bounded():
    module = _kernel(
        4097, 4097, method="block", block=(128, 128), scale=1.0
    ).to("cuda")
    with torch.inference_mode():
        peak = _peak_cuda_bytes(
            lambda: module.dequantize_weight(dtype=torch.bfloat16)
        )
    assert peak < 112 * _MIB, f"CUDA FP8 decode peaked at {peak / _MIB:.1f} MiB"


@_CUDA
def test_fp8_wide_fp64_fallback_peak_is_bounded():
    # Only the first two columns are nonzero, and their decoded weights cancel
    # exactly: 2 / 2**-129 - 2 / 2**-129 = 0. The payload is above FP32 range,
    # so the forward must take the wide FP64 fallback and keep the output finite.
    codes = torch.zeros((4096, 4096), dtype=torch.float32)
    codes[:, 0] = 2.0
    codes[:, 1] = -2.0
    module = _kernel(
        4096, 4096, method="row", scale=2.0**-129, codes=codes
    ).to("cuda")
    x = torch.zeros((1, 4096), dtype=torch.float16, device="cuda")
    x[0, 0] = x[0, 1] = 1.0
    with torch.inference_mode():
        peak = _peak_cuda_bytes(lambda: module(x))
        actual = module(x)
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, torch.zeros_like(actual))
    # The old path held full FP32 and FP64 weight planes (~192 MiB).
    assert peak < 64 * _MIB, f"wide FP64 fallback peaked at {peak / _MIB:.1f} MiB"


@_CUDA
def test_fp8_w8a8_block_fp64_peak_is_bounded():
    codes = torch.zeros((4096, 4096), dtype=torch.float32)
    codes[:, 0] = 0.25
    module = _kernel(
        4096,
        4096,
        method="block",
        block=(128, 128),
        scale=2.0**-129,
        codes=codes,
        activation_quant_method="per_token",
    ).to("cuda")
    module._scaled_mm_hard_disabled = True
    x = torch.ones((128, 4096), dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        peak = _peak_cuda_bytes(lambda: module(x))
        actual = module(x)
    # One nonzero decoded column: 0.25 / 2**-129 = 2**127, times x = 1.
    expected = torch.full_like(actual, 2.0**127)
    assert torch.equal(actual, expected)
    # The old path held a full N x K FP64 weight plane (~256 MiB).
    assert peak < 112 * _MIB, f"W8A8 block FP64 fallback peaked at {peak / _MIB:.1f} MiB"


@_LINUX
def test_fp8_prescale_cpu_peak_is_bounded():
    module = _kernel(4096, 4096, method="row", scale=1.0)
    torch.manual_seed(61)
    x = torch.randn((4096, 4096), dtype=torch.bfloat16)
    with torch.inference_mode():
        peak = _peak_cpu_bytes(lambda: module._prescale_lean_activations(x))
    # The old path held magnitude, mask, two part planes and a concatenate.
    assert peak < 128 * _MIB, f"CPU prescale peaked at {peak / _MIB:.1f} MiB"


@_CUDA
def test_fp8_prescale_cuda_peak_is_bounded():
    module = _kernel(4096, 4096, method="row", scale=1.0).to("cuda")
    torch.manual_seed(61)
    x = torch.randn((4096, 4096), dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        peak = _peak_cuda_bytes(lambda: module._prescale_lean_activations(x))
    # 64 MiB of output, one 8 MiB magnitude + comparison tile, and row data.
    # Retaining the previous tile across iterations exceeds this bound.
    assert peak < 74 * _MIB, f"CUDA prescale peaked at {peak / _MIB:.1f} MiB"


# ---------------------------------------------------------------------------
# W8A8 per-token epilogue and wide-fallback row tiling
# ---------------------------------------------------------------------------


@_CUDA
def test_fp8_w8a8_block_fast_epilogue_bounds_fp64_plane():
    """The per-token epilogue must not hold a full ``M x N`` FP64 plane."""

    out_features, in_features, rows = 8192, 4096, 2048
    if torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("native FP8 block decode requires NVIDIA SM80 or newer")
    weight_dtype = torch.float8_e4m3fn if torch.cuda.get_device_capability() >= (8, 9) else torch.float8_e5m2
    module = _kernel(
        out_features,
        in_features,
        weight_dtype=weight_dtype,
        method="block",
        block=(128, 128),
        scale=1.0,
        activation_quant_method="per_token",
    ).to("cuda")
    module._scaled_mm_hard_disabled = True
    x = torch.ones((rows, in_features), dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        peak = _peak_cuda_bytes(lambda: module(x))
        actual = module(x)
    # Unit codes and unit inverse scales decode to one, so the unscaled
    # product is ``rows x 4096`` ones; the per-token scale restores the input
    # magnitude, so every output element is ``in_features``.
    expected = torch.full_like(actual, float(in_features))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Before the epilogue row slice the full FP64 product plane added 128 MiB
    # to the 160 MiB decode peak (232 MiB total).
    assert peak < 192 * _MIB, f"W8A8 fast epilogue peaked at {peak / _MIB:.1f} MiB"


@_CUDA
def test_fp8_w8a8_block_wide_row_chunks_bound_activation_plane():
    """The wide FP64 fallback must not hold the full ``M x K`` FP64 plane."""

    out_features, in_features, rows = 4096, 14336, 2048
    codes = torch.zeros(
        (out_features, in_features), dtype=torch.float32, device="cuda"
    )
    codes[:, 0] = 0.25
    module = _kernel(
        out_features,
        in_features,
        method="block",
        block=(128, 128),
        scale=2.0**-129,
        codes=codes,
        activation_quant_method="per_token",
    ).to("cuda")
    module._scaled_mm_hard_disabled = True
    x = torch.ones((rows, in_features), dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        peak = _peak_cuda_bytes(lambda: module(x))
        actual = module(x)
    expected = torch.full_like(actual, 2.0**127)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # The pre-change fallback held a full 224 MiB FP64 activation plane beside
    # its weight chunk and parts (338 MiB total).
    assert peak < 260 * _MIB, (
        f"W8A8 block FP64 wide fallback peaked at {peak / _MIB:.1f} MiB"
    )


@_CUDA
@pytest.mark.parametrize("method", ["block", "row"])
@pytest.mark.parametrize("semantics", ["inverse", "multiplier"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp8_w8a8_epilogue_row_chunks_are_bitwise_identical(
    monkeypatch, method, semantics, dtype
):
    """Row chunking of the per-token epilogue must not change any output bit."""

    out_features, in_features, rows = 512, 512, 129
    generator = torch.Generator().manual_seed(71)
    codes = (torch.rand((out_features, in_features), generator=generator) * 2 - 1)
    if method == "row":
        scale = torch.rand((out_features,), generator=generator) + 0.5
        block = None
    else:
        scale = torch.rand((4, 4), generator=generator) + 0.5
        block = (128, 128)
    bias = torch.rand((out_features,), generator=generator) - 0.5
    module = _kernel(
        out_features,
        in_features,
        method=method,
        block=block,
        semantics=semantics,
        scale=scale,
        codes=codes,
        bias=bias,
        activation_quant_method="per_token",
    ).to("cuda")
    module._scaled_mm_hard_disabled = True
    x = torch.randn(
        (rows, in_features), generator=generator, dtype=dtype
    ).to("cuda")

    def run(budget: int) -> torch.Tensor:
        monkeypatch.setattr(
            fp8_module, "_FP8_W8A8_EPILOGUE_SCRATCH_BYTES", budget, raising=False
        )
        with torch.inference_mode():
            return module(x)

    full = run(1 << 60)
    tiny = run(1)
    assert torch.equal(tiny.view(torch.uint8), full.view(torch.uint8))
    actual = tiny
    # Independent FP64 reference for the per-token product and scale.
    x_q, scale_a = module._quantize_input_for_scaled_mm(x)
    weight64 = module.weight.to(torch.float64)
    scale64 = module.weight_scale_inv.to(torch.float64)
    if method == "block":
        decoded = weight64.reshape(4, 128, 4, 128)
        decoded = (
            decoded * scale64[:, None, :, None]
            if semantics == "multiplier"
            else decoded / scale64[:, None, :, None]
        )
        decoded = decoded.reshape(out_features, in_features)
        expected = (x_q.to(torch.float64) @ decoded.t()) * scale_a.to(torch.float64)
    else:
        scale64 = scale64.reshape(1, -1)
        product = x_q.to(torch.float64) @ weight64.t()
        product = (
            product * scale64
            if semantics == "multiplier"
            else product / scale64
        )
        expected = product * scale_a.to(torch.float64)
    expected = (expected + module.bias.to(torch.float64)).to(dtype)
    limit = 2e-2 if dtype == torch.float16 else 8e-2
    torch.testing.assert_close(actual, expected, rtol=limit, atol=limit)


@_CUDA
def test_fp8_w8a8_block_wide_row_chunks_match_unbounded(monkeypatch):
    """Row slicing the FP64 fallback must match its unbounded output bits."""

    out_features, in_features, rows = 2048, 2048, 2048
    codes = torch.zeros(
        (out_features, in_features), dtype=torch.float32, device="cuda"
    )
    codes[:, 0] = 0.25
    module = _kernel(
        out_features,
        in_features,
        method="block",
        block=(128, 128),
        scale=2.0**-129,
        codes=codes,
        activation_quant_method="per_token",
    ).to("cuda")
    module._scaled_mm_hard_disabled = True
    x = torch.ones((rows, in_features), dtype=torch.bfloat16, device="cuda")

    def run(budget: int) -> torch.Tensor:
        monkeypatch.setattr(
            fp8_module, "_FP8_W8A8_WIDE_ROW_BYTES", budget, raising=False
        )
        with torch.inference_mode():
            return module(x)

    full = run(1 << 60)
    products = []
    mm = torch.mm

    def track_product(left, right, **kwargs):
        if left.dtype != torch.float64:
            return mm(left, right, **kwargs)
        assert all(ref() is None for ref in products)
        product = mm(left, right, **kwargs)
        products.append(weakref.ref(product))
        return product

    monkeypatch.setattr(torch, "mm", track_product)
    split = run(16 * _MIB)
    assert len(products) == 2
    assert torch.equal(split.view(torch.uint8), full.view(torch.uint8))


@_CUDA
def test_fp8_w8a8_row_slices_are_cuda_graph_capturable(monkeypatch):
    """The row-sliced epilogue and wide fallback stay graph-safe."""

    codes = torch.zeros((2048, 2048), dtype=torch.float32)
    codes[:, 0] = 0.25
    module = _kernel(
        2048,
        2048,
        method="block",
        block=(128, 128),
        scale=2.0**-129,
        codes=codes,
        activation_quant_method="per_token",
    )
    module = module.to("cuda")
    module._scaled_mm_hard_disabled = True
    monkeypatch.setattr(
        fp8_module, "_FP8_W8A8_WIDE_ROW_BYTES", 16 * _MIB, raising=False
    )
    x = torch.ones((2048, 2048), dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        eager = module(x)
        static = x.clone()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = module(static)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured.view(torch.uint8), eager.view(torch.uint8))

        changed = torch.randn_like(x)
        static.copy_(changed)
        graph.replay()
        torch.cuda.synchronize()
        expected = module(changed)
    assert torch.equal(captured.view(torch.uint8), expected.view(torch.uint8))


@_CUDA
@pytest.mark.parametrize("biased", [False, True])
def test_fp8_per_token_epilogue_releases_previous_slice(monkeypatch, biased):
    # Two full FP64 slices and a short tail, writing to an existing destination.
    monkeypatch.setattr(fp8_module, "_FP8_W8A8_EPILOGUE_SCRATCH_BYTES", _MIB)
    product = torch.randn((257, 1024), device="cuda")
    scale = torch.rand((257, 1), device="cuda")
    out = torch.empty_like(product, dtype=torch.bfloat16)
    bias = torch.randn(1024, device="cuda") if biased else None

    def run():
        return fp8_module._scale_per_token_output(
            product, scale, out_device=out.device, out_dtype=out.dtype, out=out, bias=bias
        )

    peak = _peak_cuda_bytes(run)
    expected = product.double() * scale
    if biased:
        expected += bias
    assert torch.equal(out, expected.bfloat16())
    # Only the out-of-place bias addition needs a second FP64 buffer.
    assert peak <= (2 if biased else 1) * _MIB, peak
