# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded GB10 FTQ split partials, chunked parity and reducer coverage.

The Triton projection kernel is validated against an independent FP64 Torch
oracle on decode and prefill shapes, and against the unchunked single-launch
path bitwise.  A larger prefill shape pins the bounded peak scratch that fails
on the pre-fix full-tensor partial plane.
"""

from __future__ import annotations

import functools

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.nn_modules.qlinear.ftq import FTQLinear
from gptqmodel.quantization import ftq_gb10
from gptqmodel.quantization.ftq import _builtin_lut, _decode_tiles, _rate_layout, _resolve_fine_delta
from tests.memory_measurement import MIB, measure_peak_memory


def _cuda_skip_reason() -> str | None:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return "NVIDIA CUDA device required"
    if torch.cuda.get_device_capability() < (8, 0):
        return "Triton FTQ projection requires SM80 or newer"
    return None


CUDA_REQUIRED = pytest.mark.skipif(_cuda_skip_reason() is not None, reason=_cuda_skip_reason() or "")


def _align(value: int, block: int) -> int:
    return (value + block - 1) // block * block


def _packed_banks(
    out_features: int,
    in_features: int,
    rate: int,
    banks: int,
    *,
    seed: int,
    device: str = "cuda",
):
    rows = _align(out_features, 16)
    columns = _align(in_features, 16)
    tiles = (rows // 16) * (columns // 16)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    payload = torch.randint(
        0, 256, (banks * tiles * 4 * rate,), generator=generator, dtype=torch.uint8
    ).to(device)
    scales = (torch.rand((banks, rows), generator=generator, dtype=torch.float32) + 0.5).to(device)
    _, fine_bits = _rate_layout(rate)
    lut = _builtin_lut(2 if fine_bits else 0, torch.device(device))
    lut = lut.unsqueeze(0).expand(banks, -1, -1).contiguous()
    return payload, scales, lut, rows, columns, tiles


def _oracle(
    x: torch.Tensor,
    payload: torch.Tensor,
    scales: torch.Tensor,
    lut: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    rate: int,
    delta: float,
    groups: tuple[int, ...] | None,
    gated: bool,
    bias: torch.Tensor,
) -> torch.Tensor:
    rows = _align(out_features, 16)
    columns = _align(in_features, 16)
    tiles = (rows // 16) * (columns // 16)
    tile_cols = columns // 16
    experts = len(groups) if groups is not None else 1
    projections = 2 if gated else 1
    weights = []
    for bank in range(experts * projections):
        packed = payload[bank * tiles * 4 * rate : (bank + 1) * tiles * 4 * rate].view(-1, 4 * rate)
        decoded = _decode_tiles(packed, rate, delta, lut[bank])
        decoded = decoded.reshape(-1, tile_cols, 16, 16).transpose(1, 2).reshape(-1, columns)
        decoded = decoded * scales[bank][:, None].float()
        weights.append(decoded[:out_features, :in_features].double())
    bias_planes = bias.reshape(projections, experts, 1, out_features).double()
    if groups is None:
        tokens = x.double()
        gate = F.linear(tokens, weights[0], bias_planes[0, 0])
        if gated:
            up = F.linear(tokens, weights[1], bias_planes[1, 0])
            return (F.silu(gate) * up).to(x.dtype)
        return gate.to(x.dtype)
    pieces = []
    start = 0
    for expert, count in enumerate(groups):
        tokens = x[start : start + count].double()
        start += count
        if not count:
            continue
        gate = F.linear(tokens, weights[expert], bias_planes[0, expert])
        if gated:
            up = F.linear(tokens, weights[experts + expert], bias_planes[1, expert])
            pieces.append(F.silu(gate) * up)
        else:
            pieces.append(gate)
    return torch.cat(pieces).to(x.dtype)


def _cases(tokens, out_features, in_features, rate, gated, groups):
    experts = len(groups) if groups is not None else 1
    banks = experts * (2 if gated else 1)
    payload, scales, lut, _, _, _ = _packed_banks(
        out_features, in_features, rate, banks, seed=tokens + out_features + rate
    )
    generator = torch.Generator(device="cpu").manual_seed(91 + tokens)
    bias = torch.randn((banks, out_features), generator=generator, dtype=torch.float32).cuda()
    return payload, scales, lut, bias


@CUDA_REQUIRED
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("tokens", "out_features", "in_features", "rate", "gated", "groups"),
    [
        (1, 37, 67, 16, False, None),
        (4, 53, 259, 24, True, None),
        (5, 35, 65, 40, False, None),
        (17, 37, 67, 24, True, None),
        (8, 35, 65, 16, False, (3, 0, 5)),
        (8, 35, 259, 16, False, (3, 0, 5)),
        (24, 35, 65, 24, True, (19, 0, 5)),
    ],
)
def test_gb10_chunked_project_matches_torch_oracle(
    monkeypatch, dtype, tokens, out_features, in_features, rate, gated, groups
):
    monkeypatch.setattr(ftq_gb10, "driver", None)
    payload, scales, lut, bias = _cases(
        tokens, out_features, in_features, rate, gated, groups
    )
    delta = _resolve_fine_delta(rate, 0.0)
    x = torch.randn(tokens, in_features, device="cuda", dtype=dtype)
    expected = _oracle(
        x,
        payload,
        scales,
        lut,
        out_features=out_features,
        in_features=in_features,
        rate=rate,
        delta=delta,
        groups=groups,
        gated=gated,
        bias=bias,
    )

    # Force several token and reduction chunks on shapes that stay cheap enough
    # to compare directly against FP64.
    monkeypatch.setattr(ftq_gb10, "_PARTIAL_SCRATCH_BYTES", 2048)
    monkeypatch.setattr(ftq_gb10, "_REDUCE_SCRATCH_BYTES", 2048)
    reduce = ftq_gb10._reduce

    def check_scratch(partials, *args):
        row_bytes = partials.size(0) * partials.size(1) * partials.size(3) * partials.element_size()
        assert partials.nbytes <= max(ftq_gb10._PARTIAL_SCRATCH_BYTES, row_bytes)
        return reduce(partials, *args)

    monkeypatch.setattr(ftq_gb10, "_reduce", check_scratch)
    actual = ftq_gb10.project(
        x,
        payload,
        scales,
        lut,
        bias,
        out_features=out_features,
        rate=rate,
        delta=delta,
        output_dtype=dtype,
        groups=groups,
        gated=gated,
    )

    monkeypatch.setattr(ftq_gb10, "_PARTIAL_SCRATCH_BYTES", 10**9)
    monkeypatch.setattr(ftq_gb10, "_REDUCE_SCRATCH_BYTES", 10**9)
    single = ftq_gb10.project(
        x,
        payload,
        scales,
        lut,
        bias,
        out_features=out_features,
        rate=rate,
        delta=delta,
        output_dtype=dtype,
        groups=groups,
        gated=gated,
    )
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, single), "chunked projection changed row arithmetic"
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@CUDA_REQUIRED
def test_gb10_chunked_project_matches_encoded_fixture(monkeypatch):
    monkeypatch.setattr(ftq_gb10, "driver", None)
    monkeypatch.setattr(ftq_gb10, "_PARTIAL_SCRATCH_BYTES", 4096)
    monkeypatch.setattr(ftq_gb10, "_REDUCE_SCRATCH_BYTES", 4096)
    torch.manual_seed(67)
    gates = nn.Linear(259, 37, device="cuda")
    ups = nn.Linear(259, 37, device="cuda")
    gate = FTQLinear.from_linear(gates, bits=4.125, backend="torch")
    up = FTQLinear.from_linear(ups, bits=4.125, backend="torch")
    payload = torch.stack((gate.payload, up.payload))
    scales = torch.stack((gate.scales, up.scales))
    lut = torch.stack((gate.lut, up.lut))
    bias = torch.stack((gate.bias, up.bias))
    x = torch.randn(19, 259, device="cuda", dtype=torch.bfloat16)
    actual = ftq_gb10.project(
        x,
        payload,
        scales,
        lut,
        bias,
        out_features=37,
        rate=gate._rate,
        delta=gate._effective_fine_delta,
        output_dtype=x.dtype,
        gated=True,
    )
    gate_ref = F.linear(x.double(), gate.dequantize_weight().double(), gate.bias.double())
    up_ref = F.linear(x.double(), up.dequantize_weight().double(), up.bias.double())
    expected = (F.silu(gate_ref) * up_ref).to(x.dtype)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@CUDA_REQUIRED
def test_gb10_project_empty_tokens_returns_empty_output():
    payload, scales, lut, bias = _cases(1, 37, 67, 16, False, None)
    x = torch.empty((0, 67), device="cuda", dtype=torch.float16)
    out = ftq_gb10.project(
        x,
        payload,
        scales,
        lut,
        bias,
        out_features=37,
        rate=16,
        delta=0.0,
        output_dtype=torch.float16,
    )
    assert out.shape == (0, 37)
    assert out.dtype == torch.float16


@CUDA_REQUIRED
@pytest.mark.parametrize("groups", [None, (2048, 0, 2048), (4095, 0, 1)], ids=["linear", "grouped", "skewed"])
def test_gb10_split_partial_peak_is_bounded(monkeypatch, groups):
    monkeypatch.setattr(ftq_gb10, "driver", None)
    tokens, out_features, in_features, rate = 4096, 4096, 16, 16
    payload, scales, lut, bias = _cases(
        tokens, out_features, in_features, rate, True, groups
    )
    x = torch.randn(tokens, in_features, device="cuda", dtype=torch.float16)
    delta = _resolve_fine_delta(rate, 0.0)

    def check(out):
        assert out.shape == (tokens, out_features)
        assert out.dtype == torch.float16
        assert torch.isfinite(out).all()

    report = measure_peak_memory(
        lambda: ftq_gb10.project(
            x,
            payload,
            scales,
            lut,
            bias,
            out_features=out_features,
            rate=rate,
            delta=delta,
            output_dtype=torch.float16,
            groups=groups,
            gated=True,
        ),
        validate=check,
    )
    # The pre-fix path stages the full 2 x 4096 x 4096 FP32 partial plane
    # (128 MiB) and the unchunked portable reduction adds more planes.
    assert report.scratch_bytes <= 96 * MIB, (
        f"FTQ GB10 partial scratch {report.scratch_bytes / MIB:.1f} MiB exceeds "
        f"96 MiB; steady peak {report.steady_peak_bytes / MIB:.1f} MiB, "
        f"returned {report.returned_bytes / MIB:.1f} MiB"
    )


def _install_local_reducer(monkeypatch):
    if ftq_gb10.driver is None:
        pytest.skip("requires CUDA driver bindings")
    if torch.cuda.get_device_capability() == (12, 1):
        return

    @functools.cache
    def reducer(device, dtype, bias, gated):
        major, minor = torch.cuda.get_device_capability(device)
        return ftq_gb10.compile_cuda(
            ftq_gb10._SOURCE,
            b"cutlass_ftq_reduce",
            [
                f"-arch=sm_{major}{minor}",
                f"-DOUTPUT={ftq_gb10._DTYPES.index(dtype)}",
                f"-DBIAS={ftq_gb10._DTYPES.index(bias)}",
                f"-DGATED={int(gated)}",
            ],
        )

    # The shipped reducer targets SM121; compile the same source for the local
    # architecture so the native launch path is exercised on this host.
    monkeypatch.setattr(ftq_gb10, "_reducer", reducer)


@CUDA_REQUIRED
@pytest.mark.parametrize(
    ("tokens", "out_features", "in_features", "rate", "gated", "groups"),
    [
        (24, 35, 65, 24, True, (19, 0, 5)),
        (19, 37, 67, 24, True, None),
    ],
)
def test_gb10_native_reducer_matches_chunked_oracle(
    monkeypatch, tokens, out_features, in_features, rate, gated, groups
):
    _install_local_reducer(monkeypatch)
    payload, scales, lut, bias = _cases(
        tokens, out_features, in_features, rate, True, groups
    )
    x = torch.randn(tokens, in_features, device="cuda", dtype=torch.float16)
    delta = _resolve_fine_delta(rate, 0.0)
    monkeypatch.setattr(ftq_gb10, "_PARTIAL_SCRATCH_BYTES", 4096)
    chunked = ftq_gb10.project(
        x,
        payload,
        scales,
        lut,
        bias,
        out_features=out_features,
        rate=rate,
        delta=delta,
        output_dtype=x.dtype,
        groups=groups,
        gated=gated,
    )
    monkeypatch.setattr(ftq_gb10, "_PARTIAL_SCRATCH_BYTES", int(1e9))
    single = ftq_gb10.project(
        x,
        payload,
        scales,
        lut,
        bias,
        out_features=out_features,
        rate=rate,
        delta=delta,
        output_dtype=x.dtype,
        groups=groups,
        gated=gated,
    )
    assert torch.equal(chunked, single), "native reducer changed chunked slice arithmetic"
    expected = _oracle(
        x,
        payload,
        scales,
        lut,
        out_features=out_features,
        in_features=in_features,
        rate=rate,
        delta=delta,
        groups=groups,
        gated=gated,
        bias=bias,
    )
    torch.testing.assert_close(chunked, expected, rtol=2e-3, atol=2e-3)


@CUDA_REQUIRED
@pytest.mark.parametrize("gated", [False, True])
def test_gb10_projection_spans_cuda_grid_limit(monkeypatch, gated):
    """The 65,536th task plane must write the correct row and projection."""
    monkeypatch.setattr(ftq_gb10, "driver", None)
    tokens = (65536 // (2 if gated else 1)) * 16
    n, k, rate = 8, 16, 16
    args = _cases(tokens, n, k, rate, gated, None)
    x = torch.randn(tokens, k, device="cuda", dtype=torch.float16)
    kwargs = {"out_features": n, "rate": rate, "delta": 0.0, "output_dtype": x.dtype, "gated": gated}
    expected = ftq_gb10.project(torch.cat((x[:16], x[-16:])), *args, **kwargs)
    out = ftq_gb10.project(x, *args, **kwargs)
    assert torch.equal(torch.cat((out[:16], out[-16:])), expected)
