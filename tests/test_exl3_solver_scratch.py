# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded scratch and parity for the EXL3 quantization solver."""

from __future__ import annotations

import math

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize
from gptqmodel.exllamav3.util.hadamard import get_hadamard_dt


_MIB = 1 << 20
_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="accelerator unavailable"
        ),
    ),
]


def _cpu_peak(fn):
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as profiler:
        result = fn()
    events = [event for event in profiler.events() if event.self_cpu_memory_usage != 0]
    events.sort(key=lambda event: (event.time_range.start, event.time_range.end))
    live = 0
    peak = 0
    for event in events:
        live += event.self_cpu_memory_usage
        peak = max(peak, live)
    return peak, result


def _cuda_peak(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before, result


def _peak(device, fn):
    if str(device).startswith("cuda"):
        return _cuda_peak(fn)
    return _cpu_peak(fn)


def _new_helper(name):
    helper = getattr(quantize, name, None)
    if helper is None:
        pytest.skip(f"{name} is introduced by the scratch-bounding change")
    return helper


@pytest.mark.parametrize("device", _DEVICES)
def test_reconstruction_error_metrics_scratch_is_bounded(device):
    torch.manual_seed(17)
    error = torch.randn(2048, 4096, dtype=torch.float32).to(device)
    reference = torch.randn(2048, 4096, dtype=torch.float32).to(device)
    peak, metrics = _peak(
        device,
        lambda: quantize.reconstruction_error_metrics(error, reference),
    )
    assert metrics["error_finite"] and metrics["reference_finite"]
    assert peak <= 48 * _MIB, (
        f"reconstruction_error_metrics scratch {peak / _MIB:.1f} MiB exceeded 48 MiB"
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_reconstruction_error_metrics_matches_full_plane_oracle(device):
    torch.manual_seed(23)
    reference = torch.randn(512, 768, dtype=torch.float32).to(device)
    error = torch.randn(512, 768, dtype=torch.float32).to(device)
    actual = quantize.reconstruction_error_metrics(error, reference)

    error_sq = error.square()
    reference_sq = reference.square()
    tile_sse = error_sq.reshape(32, 16, 48, 16).sum(dim=(1, 3)).flatten()
    assert actual["error_sum_sq"] == pytest.approx(error_sq.sum().item(), rel=1e-5)
    assert actual["reference_sum_sq"] == pytest.approx(
        reference_sq.sum().item(), rel=1e-5
    )
    assert actual["mean_abs_error"] == pytest.approx(
        error.abs().mean().item(), rel=1e-5
    )
    assert actual["max_abs_error"] == pytest.approx(
        error.abs().max().item(), rel=1e-6
    )
    assert actual["tile_sse_sum"] == pytest.approx(tile_sse.sum().item(), rel=1e-5)
    assert actual["tile_sse_max"] == pytest.approx(tile_sse.max().item(), rel=1e-6)
    assert actual["reference_finite"] and actual["error_finite"]


@pytest.mark.parametrize("device", _DEVICES)
def test_residual_reconstruction_metrics_matches_full_plane_oracle(device):
    helper = _new_helper("_residual_reconstruction_error_metrics")
    torch.manual_seed(29)
    reference = torch.randn(2048, 4096, dtype=torch.float32).to(device)
    quantized = torch.randn(2048, 4096, dtype=torch.float32).to(device)
    actual = helper(reference, quantized)
    error = reference - quantized
    error_sq = error.square()
    tile_sse = error_sq.reshape(128, 16, 256, 16).sum(dim=(1, 3)).flatten()
    assert actual["error_sum_sq"] == pytest.approx(error_sq.sum().item(), rel=1e-5)
    assert actual["reference_sum_sq"] == pytest.approx(
        reference.square().sum().item(), rel=1e-5
    )
    assert actual["mean_abs_error"] == pytest.approx(
        error.abs().mean().item(), rel=1e-5
    )
    assert actual["max_abs_error"] == pytest.approx(
        error.abs().max().item(), rel=1e-6
    )
    assert actual["tile_sse_sum"] == pytest.approx(tile_sse.sum().item(), rel=1e-5)
    assert actual["tile_sse_max"] == pytest.approx(tile_sse.max().item(), rel=1e-6)
    assert actual["reference_finite"] and actual["error_finite"]


def _full_plane_hessian_proxy(reference, quantized, Hd, sv, need_transform):
    error = reference - quantized
    if need_transform:
        had = get_hadamard_dt(128, Hd.device, torch.float32, 1 / math.sqrt(128))

        def right(x):
            out = torch.empty_like(x)
            for start in range(0, x.shape[1], 128):
                out[:, start : start + 128] = x[:, start : start + 128] @ had
            return out

        error = right(error) * sv
        weight = right(reference) * sv
    else:
        weight = reference
    num = (error * (Hd @ error)).sum().double()
    den = (weight * (Hd @ weight)).sum().double()
    e_sq = error.square().sum(dtype=torch.float64)
    w_sq = weight.square().sum(dtype=torch.float64)
    return num, e_sq, den, w_sq


@pytest.mark.parametrize("device", _DEVICES)
def test_chunked_hessian_proxy_matches_full_plane_oracle(device):
    helper = _new_helper("_chunked_hessian_proxy_metrics")
    torch.manual_seed(31)
    rows, columns = 256, 512
    reference = torch.randn(rows, columns, dtype=torch.float32).to(device)
    quantized = torch.randn(rows, columns, dtype=torch.float32, device=device)
    basis = torch.randn(rows, rows, dtype=torch.float32, device=device)
    Hd = basis @ basis.T / rows + torch.eye(rows, dtype=torch.float32, device=device)
    sv = (torch.randn(1, columns, dtype=torch.float32, device=device) * 0.1 + 1.0)
    for need_transform in (False, True):
        actual = helper(
            reference,
            quantized,
            Hd,
            sv,
            need_output_transform=need_transform,
            need_unreg_norm=True,
        )
        expected = _full_plane_hessian_proxy(
            reference, quantized, Hd, sv, need_transform
        )
        for got, want in zip(actual, expected):
            assert got.item() == pytest.approx(want.item(), rel=1e-6, abs=1e-9)


def test_all_finite_rows_checks_late_rows():
    helper = _new_helper("_all_finite_rows")
    tensor = torch.randn(64, 32)
    assert helper(tensor) is True
    tensor[-1, -1] = float("inf")
    assert helper(tensor) is False
    tensor[-1, -1] = float("nan")
    assert helper(tensor) is False
    assert helper(torch.empty(0, 32)) is True


@pytest.mark.parametrize("device", _DEVICES)
def test_regularized_congruence_scratch_is_bounded(device):
    torch.manual_seed(41)
    size = 4096
    hessian = torch.randn(size, size, dtype=torch.float32, device=device)
    signs = torch.randn(size, 1, dtype=torch.float32, device=device)
    diag_mean = hessian.diagonal().mean()
    quant_args = {"sigma_reg": 0.025}
    peak, _ = _peak(
        device,
        lambda: quantize.regularize_and_transform_hessian_(
            hessian, su=signs, diag_mean=diag_mean, quant_args=quant_args
        ),
    )
    assert quant_args["hessian_symmetry_restoration"] == (
        quantize.EXL3_HESSIAN_SYMMETRY_CONTRACT
    )
    assert torch.equal(hessian, hessian.T)
    assert peak <= 80 * _MIB, (
        f"EXL3 congruence scratch {peak / _MIB:.1f} MiB exceeded 80 MiB"
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_regularized_congruence_matches_full_plane_oracle(device):
    torch.manual_seed(43)
    size = 512
    base = torch.randn(size, size, dtype=torch.float32, device=device)
    hessian = base.T @ base / size + torch.eye(size, device=device) * 0.1
    del base
    signs = (torch.randn(size, 1, device=device).sign() + 1e-5).sign().float()
    diag_mean = hessian.diagonal().mean()
    quant_args = {"sigma_reg": 0.025}
    expected_hessian = hessian.clone()
    quantize.regularize_and_transform_hessian_(
        hessian, su=signs, diag_mean=diag_mean, quant_args=quant_args
    )

    transformed = expected_hessian.double()
    su64 = signs.double()
    transformed *= su64.transpose(0, 1)
    transformed *= su64
    regularization = 0.025 * float(diag_mean.item())
    transformed.diagonal().add_(regularization)
    had = get_hadamard_dt(128, device, torch.float64, 1 / math.sqrt(128))
    for start in range(0, size, 128):
        transformed[:, start : start + 128] = (
            transformed[:, start : start + 128] @ had
        )
    for start in range(0, size, 128):
        transformed[start : start + 128, :] = (
            had @ transformed[start : start + 128, :]
        )
    transformed = (transformed + transformed.T) * 0.5
    expected = transformed.float()

    max_diff = (hessian - expected).abs().max().item()
    assert max_diff <= 1e-5, f"congruence differs from full-plane FP64 oracle by {max_diff}"
    assert torch.equal(hessian, hessian.T)
    assert quant_args["hessian_numerical_contract"] == (
        quantize.EXL3_HESSIAN_NUMERICAL_CONTRACT
    )
    assert quant_args["hessian_transform_compute_dtype"] == "torch.float64"
    assert quant_args["hessian_regularization_diagonal_addend"] == pytest.approx(
        regularization
    )


def _quantize_inputs(k, n, device, seed=51):
    target = torch.device(device)
    generator = torch.Generator(device=target).manual_seed(seed)
    weight = torch.randn(
        k, n, dtype=torch.float32, device=target, generator=generator
    )
    x = torch.randn(
        max(1, k // 8), k, dtype=torch.float32, device=target, generator=generator
    )
    hessian = x.T @ x / max(1, k // 8) + torch.eye(
        k, dtype=torch.float32, device=target
    ) * 0.5
    return weight, hessian


def _quantize_args(device, bits=4):
    return {
        "K": bits,
        "devices": [torch.device(device)],
        "apply_out_scales": None,
        "sigma_reg": 0.025,
        "seed": 787,
        "mul1": True,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="EXL3 quantization requires CUDA")
def test_quantize_exl3_solver_scratch_is_bounded():
    device = torch.device("cuda", torch.cuda.current_device())
    k, n = 2048, 4096
    quantize.clear_tile_workspace()
    warm_weight, warm_hessian = _quantize_inputs(k, n, device, seed=53)
    quantize.quantize_exl3(
        warm_weight,
        {"H": warm_hessian, "count": k, "finalized": False, "single_use": True},
        _quantize_args(device),
        False,
    )
    del warm_weight, warm_hessian

    weight, hessian = _quantize_inputs(k, n, device, seed=59)
    peak, _ = _peak(
        "cuda",
        lambda: quantize.quantize_exl3(
            weight,
            {"H": hessian, "count": k, "finalized": False, "single_use": True},
            _quantize_args(device),
            False,
        ),
    )
    quantize.clear_tile_workspace()
    assert peak <= 160 * _MIB, (
        f"EXL3 solver scratch {peak / _MIB:.1f} MiB exceeded 160 MiB"
    )
