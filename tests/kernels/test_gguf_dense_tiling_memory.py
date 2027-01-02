# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bound GGUF dense-fallback forward scratch with column tiles and row chunks.

``GGUFTorchLinear._forward_dequant_matmul`` and ``_forward_wide_dequant`` used
to reconstruct the whole ``[in_features, out_features]`` weight plane before a
single matmul, and ``GGUFCudaKernel``'s exact biased epilogue did the same.  The
full-plane weight and its transposed FP32 output overlapped with the product
and activation planes.  Large layers now decode bounded output-feature tiles
and stream row chunks, keeping the public output dtype and rounding contract.

The peak tests fail on the pre-fix full-plane fallback.  The parity tests
compare every specialized decoder and the tiled forward paths with the
independent NumPy decoder and an FP64 Torch matmul, including small-M decode
and large-M prefill shapes.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest
import torch

import gptqmodel.nn_modules.qlinear.gguf as gguf_module
from gptqmodel.nn_modules.qlinear.gguf import (
    GGUFTorchLinear,
    _dequantize_gguf_tensor_numpy,
)
from gptqmodel.nn_modules.qlinear.gguf_cpp import GGUFCudaKernel


MIB = 1024 * 1024

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm GPU required"
)

_SCALE_SLICES = {
    "Q4_0": ((0, 2, torch.float16),),
    "Q8_0": ((0, 2, torch.float16),),
    "Q4_K": ((0, 2, torch.float16), (2, 4, torch.float16)),
    "Q5_K": ((0, 2, torch.float16), (2, 4, torch.float16)),
    "Q6_K": ((208, 210, torch.float16),),
    "Q1_0": ((0, 2, torch.float16),),
    "Q1_0_g128": ((0, 2, torch.float16),),
    "Q2_0": ((0, 2, torch.float16),),
    "Q8_K": ((0, 4, torch.float32),),
    "TQ1_0": ((52, 54, torch.float16),),
    "TQ2_0": ((64, 66, torch.float16),),
}


def _make_module(
    bits: str,
    in_features: int,
    out_features: int,
    *,
    bias: bool = False,
    seed: int = 2026,
):
    module = GGUFTorchLinear(
        bits=bits,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        register_buffers=True,
    ).eval()
    generator = torch.Generator().manual_seed(seed)
    qweight = torch.randint(
        0, 256, module.qweight.shape, generator=generator, dtype=torch.uint8
    )
    blocks = qweight.view(out_features, -1, module.gguf_type_size)
    for start, stop, dtype in _SCALE_SLICES[module.gguf_tensor_qtype]:
        scale = torch.tensor([0.01], dtype=dtype).view(torch.uint8)
        blocks[..., start:stop] = scale
    state = {"qweight": qweight}
    if bias:
        bias_generator = torch.Generator().manual_seed(7)
        state["bias"] = (
            torch.randn(out_features, generator=bias_generator, dtype=torch.float32)
            * 0.01
        )
    module.load_state_dict(state, strict=True)
    return module


def _peak_bytes(fn) -> tuple[int, torch.Tensor]:
    for _ in range(2):
        warm = fn()
        del warm
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    return peak, output


def _profiler_peak(fn) -> tuple[int, torch.Tensor]:
    """Peak of positive Torch CPU allocation events during ``fn``."""

    with torch.profiler.profile(profile_memory=True) as prof:
        output = fn()
    events = []
    for event in prof.events():
        value = getattr(event, "self_cpu_memory_usage", 0)
        if value:
            events.append((event.time_range.start, event.time_range.end, value))
    events.sort(key=lambda item: (item[0], item[1]))
    current = peak = 0
    for _start, _end, value in events:
        current += value
        peak = max(peak, current)
    return peak, output


def _reference_weight(module: GGUFTorchLinear) -> torch.Tensor:
    raw = module.qweight.detach().cpu().numpy()
    decoded = _dequantize_gguf_tensor_numpy(raw, module.gguf_tensor_qtype)
    return torch.from_numpy(
        np.ascontiguousarray(np.asarray(decoded, dtype=np.float32)[
            :, : module.in_features
        ])
    )


def _assert_matches_fp64_oracle(
    actual: torch.Tensor,
    module: GGUFTorchLinear,
    x: torch.Tensor,
) -> None:
    weight = _reference_weight(module)
    if not module._use_fp32_gguf_weight(x.dtype, device=x.device):
        # The narrow dense fallback decodes weights into the activation dtype
        # before the FP32-accumulating matmul.
        weight = weight.to(x.dtype)
    weight = weight.double()
    expected = x.detach().cpu().double() @ weight.T
    if module.bias is not None:
        expected = expected + module.bias.detach().cpu().double()
    expected = expected.to(actual.dtype)
    tolerances = {
        torch.bfloat16: (2e-2, 5e-3),
        torch.float16: (5e-3, 2e-3),
        torch.float32: (2e-5, 1e-3),
    }
    rtol, atol = tolerances[actual.dtype]
    torch.testing.assert_close(
        actual.detach().cpu().float(),
        expected.float(),
        rtol=rtol,
        atol=atol,
    )


@requires_cuda
@pytest.mark.cuda
def test_wide_tiled_cuda_peak_is_bounded():
    in_features = out_features = 4096
    rows = 512
    module = _make_module("q8_0", in_features, out_features).cuda()
    x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda")

    with torch.inference_mode():
        peak, output = _peak_bytes(lambda: module(x))

    assert output.shape == (rows, out_features)
    assert output.dtype == torch.bfloat16
    # Full-plane fallback peaks at 128 MiB (FP32 weight plus transpose).
    assert peak <= 80 * MIB, (
        f"wide tiled fallback peaked at {peak / MIB:.2f} MiB (limit 80 MiB)"
    )
    assert not any(
        torch.is_tensor(value) and value.numel() >= in_features * out_features
        for value in vars(module).values()
    )


@requires_cuda
@pytest.mark.cuda
def test_narrow_tiled_cuda_peak_is_bounded():
    in_features = out_features = 4096
    rows = 512
    module = _make_module("q8_0", in_features, out_features).cuda()
    x = torch.randn(rows, in_features, dtype=torch.float16, device="cuda")

    with torch.inference_mode():
        peak, output = _peak_bytes(lambda: module(x))

    assert output.shape == (rows, out_features)
    assert output.dtype == torch.float16
    # Full-plane fallback peaks at 64 MiB (FP16 weight plus transpose) on
    # RTX 4090 and 72 MiB on RTX 5090; tiled peaks are 36 and 56 MiB.
    assert peak <= 60 * MIB, (
        f"narrow tiled fallback peaked at {peak / MIB:.2f} MiB (limit 60 MiB)"
    )
    assert not any(
        torch.is_tensor(value) and value.numel() >= in_features * out_features
        for value in vars(module).values()
    )


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("rows", "limit_mib"),
    [(1, 64), (2048, 140), (4096, 180)],
)
def test_exact_bias_cuda_peak_is_bounded(rows: int, limit_mib: int):
    ok, error = GGUFCudaKernel.cached_validate_once()
    if not ok:
        pytest.skip(f"GGML CUDA backend unavailable: {error}")

    in_features, out_features = 2048, 8192
    module = GGUFCudaKernel(
        bits="q8_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
    ).eval()
    module.load_state_dict(
        _make_module("q8_0", in_features, out_features, bias=True).state_dict(),
        strict=True,
    )
    module = module.to("cuda")
    x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda")

    with torch.inference_mode():
        peak, output = _peak_bytes(lambda: module(x))

    assert output.shape == (rows, out_features)
    assert output.dtype == torch.bfloat16
    assert peak <= limit_mib * MIB, (
        f"exact-bias {rows}-row forward peaked at {peak / MIB:.2f} MiB "
        f"(limit {limit_mib} MiB)"
    )
    assert not any(
        torch.is_tensor(value) and value.numel() >= in_features * out_features
        for value in vars(module).values()
    )


@pytest.mark.parametrize(
    ("dtype", "limit_mib"),
    [(torch.bfloat16, 80), (torch.float32, 60)],
)
def test_cpu_dense_tiling_peak_is_bounded(dtype: torch.dtype, limit_mib: int):
    in_features = out_features = 4096
    rows = 128  # above the CPU fused-forward row gate
    module = _make_module("q8_0", in_features, out_features)
    x = torch.randn(rows, in_features, dtype=dtype)

    with torch.inference_mode():
        for _ in range(2):
            warm = module(x)
            del warm
        peak, output = _profiler_peak(lambda: module(x))

    assert output.shape == (rows, out_features)
    assert output.dtype == dtype
    # Full-plane fallback peaks at 128 MiB.
    assert peak <= limit_mib * MIB, (
        f"CPU {dtype} tiled fallback peaked at {peak / MIB:.2f} MiB "
        f"(limit {limit_mib} MiB)"
    )
    assert not any(
        torch.is_tensor(value) and value.numel() >= in_features * out_features
        for value in vars(module).values()
    )


@pytest.mark.parametrize("rows", [0, 1, 585, 586, 4096, 16384])
def test_row_chunks_stay_within_budget(rows: int):
    row_bytes = 14336 * torch.float32.itemsize
    budget_bytes = 32 * MIB
    budget_rows = budget_bytes // row_bytes
    chunk_rows = gguf_module._gguf_row_chunk_rows(rows, row_bytes, budget_bytes)

    if rows == 0:
        assert chunk_rows == 0
        return
    assert 1 <= chunk_rows <= min(rows, budget_rows)
    covered = 0
    while covered < rows:
        stop = min(covered + chunk_rows, rows)
        assert stop - covered <= budget_rows
        covered = stop
    assert covered == rows


@requires_cuda
@pytest.mark.cuda
def test_large_row_wide_peak_is_bounded():
    in_features, out_features, rows = 14336, 384, 4096
    module = _make_module("q8_0", in_features, out_features).cuda()
    x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda")
    assert module._can_tile_dense(
        x, module.bias, weight_element_bytes=torch.float32.itemsize
    )

    with torch.inference_mode():
        peak, output = _peak_bytes(lambda: module(x))

    assert output.shape == (rows, out_features)
    assert output.dtype == torch.bfloat16
    # The full-plane fallback peaks at 259 MiB; a four-chunk cap still peaks
    # at 136 MiB for this row count.  The bounded budget stays near 80 MiB.
    assert peak <= 100 * MIB, (
        f"large-row tiled fallback peaked at {peak / MIB:.2f} MiB "
        "(limit 100 MiB)"
    )


_RANGE_QTYPES = [
    "q4_0",
    "q8_0",
    "q4_k_m",
    "q5_k_m",
    "q6_k",
    "q1_0",
    "q2_0",
    "q8_k",
    "tq1_0",
    "tq2_0",
]


@pytest.mark.parametrize("bits", _RANGE_QTYPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_dequantize_weight_range_matches_full_plane_bitwise(
    bits: str, dtype: torch.dtype, device: str
):
    in_features, out_features = 1024, 768
    module = _make_module(bits, in_features, out_features).to(device)

    with torch.inference_mode():
        expected = module.dequantize_weight(device=device, dtype=dtype)
        pieces = [
            module.dequantize_weight_range(start, stop, device=device, dtype=dtype)
            for start, stop in ((0, 1), (1, 333), (333, 511), (511, out_features))
        ]
        empty = module.dequantize_weight_range(7, 7, device=device, dtype=dtype)

    assert torch.equal(torch.cat(pieces, dim=1), expected)
    assert empty.shape == (in_features, 0)
    assert empty.dtype == dtype


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("bits", "dtype", "bias", "in_features", "out_features", "rows"),
    [
        pytest.param("q8_0", torch.float16, False, 1024, 16384, 1, id="narrow-decode"),
        pytest.param("q8_0", torch.float16, False, 1024, 16384, 256, id="narrow-prefill"),
        pytest.param("q8_0", torch.bfloat16, False, 1024, 8192, 1, id="wide-decode"),
        pytest.param("q8_0", torch.bfloat16, True, 1024, 8192, 1, id="wide-bias-decode"),
        pytest.param("q8_0", torch.bfloat16, False, 1024, 8192, 512, id="wide-prefill"),
        pytest.param("q8_0", torch.bfloat16, True, 1024, 8192, 512, id="wide-bias-prefill"),
        pytest.param("q4_0", torch.float16, False, 1024, 16384, 1, id="q4_0-narrow"),
        pytest.param("q4_k_m", torch.bfloat16, True, 1024, 8192, 1, id="q4_k-wide"),
        pytest.param("q5_k_m", torch.bfloat16, False, 1024, 8192, 1, id="q5_k-wide"),
        pytest.param("q6_k", torch.bfloat16, False, 1024, 8192, 1, id="q6_k-wide"),
        pytest.param("q1_0", torch.bfloat16, False, 1024, 8192, 1, id="q1_0-wide"),
        pytest.param("q2_0", torch.bfloat16, False, 1024, 8192, 1, id="q2_0-wide"),
        pytest.param("q8_k", torch.bfloat16, False, 1024, 8192, 1, id="q8_k-wide"),
        pytest.param("tq1_0", torch.bfloat16, False, 1024, 8192, 1, id="tq1_0-wide"),
        pytest.param("tq2_0", torch.bfloat16, False, 1024, 8192, 1, id="tq2_0-wide"),
    ],
)
def test_tiled_forward_matches_fp64_oracle(
    bits: str,
    dtype: torch.dtype,
    bias: bool,
    in_features: int,
    out_features: int,
    rows: int,
):
    module = _make_module(
        bits, in_features, out_features, bias=bias
    ).to("cuda")
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda")
    element_bytes = 4 if dtype == torch.bfloat16 else torch.empty(
        0, dtype=dtype
    ).element_size()
    assert module._can_tile_dense(
        x, module.bias, weight_element_bytes=element_bytes
    )

    with torch.inference_mode():
        actual = module(x)

    assert actual.shape == (rows, out_features)
    assert actual.dtype == dtype
    _assert_matches_fp64_oracle(actual, module, x)


@requires_cuda
@pytest.mark.cuda
def test_exact_bias_cuda_tiled_forward_matches_fp64_oracle():
    ok, error = GGUFCudaKernel.cached_validate_once()
    if not ok:
        pytest.skip(f"GGML CUDA backend unavailable: {error}")

    in_features, out_features = 1024, 8192
    module = GGUFCudaKernel(
        bits="q8_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
    ).eval()
    module.load_state_dict(
        _make_module(
            "q8_0", in_features, out_features, bias=True
        ).state_dict(),
        strict=True,
    )
    module = module.to("cuda")
    for rows in (1, 512):
        x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda")
        assert module._can_tile_dense(
            x, module.bias, weight_element_bytes=4
        )
        with torch.inference_mode():
            actual = module(x)
        assert actual.dtype == torch.bfloat16
        _assert_matches_fp64_oracle(actual, module, x)


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("bits", "dtype", "in_features", "out_features", "rows"),
    [
        ("q8_0", torch.bfloat16, 1024, 8192, 512),
        ("q8_0", torch.float16, 1024, 16384, 256),
    ],
)
def test_tiled_forward_row_chunks_match_fp64_oracle(
    monkeypatch,
    bits: str,
    dtype: torch.dtype,
    in_features: int,
    out_features: int,
    rows: int,
):
    monkeypatch.setattr(
        gguf_module, "_GGUF_DENSE_ROW_CHUNK_BYTES", 1 * MIB
    )
    module = _make_module(bits, in_features, out_features).to("cuda")
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda")
    element_bytes = 4 if dtype == torch.bfloat16 else torch.empty(
        0, dtype=dtype
    ).element_size()
    assert module._can_tile_dense(
        x, module.bias, weight_element_bytes=element_bytes
    )

    with torch.inference_mode():
        actual = module(x)

    assert actual.shape == (rows, out_features)
    assert actual.dtype == dtype
    _assert_matches_fp64_oracle(actual, module, x)


@requires_cuda
@pytest.mark.cuda
def test_tiled_forward_keeps_grad_path_and_packed_storage():
    in_features, out_features = 1024, 8192
    module = _make_module(
        "q8_0", in_features, out_features, bias=True
    ).to("cuda")
    qweight = module.qweight.clone()
    x = torch.randn(
        2, in_features, dtype=torch.bfloat16, device="cuda", requires_grad=True
    )
    assert not module._can_tile_dense(
        x, module.bias, weight_element_bytes=4
    )

    output = module(x)
    assert output.dtype == torch.bfloat16
    output.float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    expected_grad = _reference_weight(module).sum(dim=0).to(torch.bfloat16)
    torch.testing.assert_close(
        x.grad[0].detach().cpu().float(),
        expected_grad.float(),
        rtol=2e-2,
        atol=5e-2,
    )
    assert torch.equal(module.qweight, qweight)
    assert not any(
        torch.is_tensor(value) and value.numel() >= in_features * out_features
        for value in vars(module).values()
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cpu_tiled_forward_matches_fp64_oracle(dtype: torch.dtype):
    in_features, out_features, rows = 1024, 8192, 65
    module = _make_module("q8_0", in_features, out_features)
    x = torch.randn(rows, in_features, dtype=dtype)
    assert module._can_tile_dense(
        x, module.bias, weight_element_bytes=torch.float32.itemsize
    )

    with torch.inference_mode():
        actual = module(x)

    assert actual.shape == (rows, out_features)
    assert actual.dtype == dtype
    _assert_matches_fp64_oracle(actual, module, x)
