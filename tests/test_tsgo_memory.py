# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""TSGO quantization-time scratch bounds and numerical parity."""

from __future__ import annotations

import weakref

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.quantization import tsgo as tsgo_mod
from gptqmodel.quantization.config import TSGOConfig
from gptqmodel.quantization.tsgo import (
    TSGO,
    _factor_damped_hessian,
    assign_codes_gptq,
    fit_stage1_grid,
    refine_scales,
)
from tests.memory_measurement import measure_peak_memory


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
_MIB = 1 << 20
_FP16_MAX = float(torch.finfo(torch.float16).max)
_FP16_MIN_POSITIVE = 2.0**-24


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops in one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _measure(fn, inputs=()):
    probe = _LiveBytesProbe(ignore=inputs)
    with probe:
        out = fn()
    return out, probe.peak


def _require_device(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")


def _inputs(device, rows=2048, columns=2048, groups=128):
    generator = torch.Generator().manual_seed(7)
    weight = torch.randn(rows, columns, generator=generator).to(device)
    calibration = torch.randn(128, columns, generator=generator)
    hessian = (calibration.T @ calibration / 64.0 + 0.05 * torch.eye(columns)).to(device)
    drift = (torch.randn(128, columns, generator=generator).T @ calibration / 32.0).to(device)
    ranges = [(start, min(start + groups, columns)) for start in range(0, columns, groups)]
    group_of_column = torch.arange(columns, device=device) // groups
    return weight, hessian, drift, ranges, group_of_column


def _fp64_objective(weight, hessian, drift, reconstruction):
    w = weight.double()
    q = reconstruction.double()
    h = hessian.double()
    error = q - w
    value = 0.5 * torch.sum((error @ h) * error)
    if drift is not None:
        value = value + torch.sum((w @ drift.double()) * error)
    return float(value)


def _reference_factor(hessian, damp_percent):
    h = hessian.to(dtype=torch.float32)
    damped = h.clone()
    diagonal = damped.diagonal()
    live = diagonal != 0
    live_mean = diagonal.sum() / live.sum().clamp_min(1)
    diagonal.copy_(torch.where(live, diagonal, live_mean))
    diagonal.add_(live_mean * damp_percent)
    chol, info = torch.linalg.cholesky_ex(damped)
    assert int(info.item()) == 0
    inverse = torch.cholesky_inverse(chol)
    lower, info = torch.linalg.cholesky_ex(inverse)
    assert int(info.item()) == 0
    return lower.transpose(-1, -2).contiguous()


def _reference_scale_from_fp64(raw):
    return raw.clamp(_FP16_MIN_POSITIVE, _FP16_MAX).to(dtype=torch.float16).to(dtype=torch.float32)


def _reference_fp16_adjacent(scales):
    half = scales.to(dtype=torch.float16).contiguous()
    bits = half.view(torch.int16).to(dtype=torch.int32) & 0x7FFF
    upper_limit = 0x7BFF

    def decode(candidate_bits):
        valid = (candidate_bits >= 1) & (candidate_bits <= upper_limit)
        clamped = candidate_bits.clamp(1, upper_limit).to(dtype=torch.int16)
        values = clamped.view(torch.float16).to(dtype=torch.float32)
        return values, valid

    previous, previous_valid = decode(bits - 1)
    following, following_valid = decode(bits + 1)
    return (
        torch.where(previous_valid, previous, torch.full_like(previous, float("nan"))),
        torch.where(following_valid, following, torch.full_like(following, float("nan"))),
    )


def _reference_refine(
    weight,
    hessian,
    drift,
    scales,
    zeros,
    codes,
    ranges,
    sweeps,
    value_limit=None,
):
    w = weight.to(dtype=torch.float32)
    h = hessian.to(device=w.device, dtype=torch.float32)
    d = None if drift is None else drift.to(device=w.device, dtype=torch.float32)
    s = scales.to(device=w.device, dtype=torch.float32).clone()
    z = zeros.to(device=w.device, dtype=torch.float32)
    c = codes.to(device=w.device, dtype=torch.float32)
    q = torch.empty_like(w)
    for group, (start, end) in enumerate(ranges):
        q[:, start:end] = s[:, group : group + 1] * (c[:, start:end] - z[:, group : group + 1])
    residual = w - q
    for _ in range(sweeps):
        for group, (start, end) in enumerate(ranges):
            u = c[:, start:end] - z[:, group : group + 1]
            h_group = h[start:end, start:end]
            d_quad = torch.sum(u * (u @ h_group), dim=1)
            b_lin = torch.sum(u * (residual @ h[:, start:end]), dim=1)
            if d is not None:
                b_lin -= torch.sum(u * (w @ d[:, start:end]), dim=1)
            threshold = 1e-12 * torch.diagonal(h).max() * torch.sum(u * u, dim=1)
            usable = torch.isfinite(d_quad) & torch.isfinite(b_lin) & (d_quad > threshold) & (d_quad > 0.0)
            old = s[:, group]
            max_code = u.abs().amax(dim=1)
            if value_limit is None:
                upper_bound = torch.full_like(old, _FP16_MAX)
            else:
                limit = float(value_limit)
                upper_bound = torch.where(
                    max_code > 0,
                    torch.full_like(old, limit) / max_code.clamp_min(1e-12),
                    torch.full_like(old, _FP16_MAX),
                ).clamp(max=_FP16_MAX)
            lower_bound = torch.full_like(old, _FP16_MIN_POSITIVE)
            continuous = old + torch.where(usable, b_lin / d_quad, torch.zeros_like(old))
            projected = torch.where(
                usable & torch.isfinite(continuous),
                _reference_scale_from_fp64(continuous.clamp(lower_bound, upper_bound)),
                old,
            )
            previous, following = _reference_fp16_adjacent(projected)
            best_scale = old.clone()
            best_delta_loss = torch.zeros_like(old)
            tolerance = 1e-12 * torch.maximum(torch.ones_like(d_quad), (d_quad * old * old).abs())
            for candidate in (projected, previous, following):
                valid = torch.isfinite(candidate) & (candidate >= lower_bound) & (candidate <= upper_bound) & usable
                delta = candidate - old
                delta_loss = 0.5 * d_quad * delta * delta - b_lin * delta
                accept = valid & (delta_loss < best_delta_loss - tolerance)
                best_scale = torch.where(accept, candidate, best_scale)
                best_delta_loss = torch.where(accept, delta_loss, best_delta_loss)
            s[:, group] = best_scale
            q[:, start:end] = best_scale.unsqueeze(1) * u
            residual[:, start:end] = w[:, start:end] - q[:, start:end]
    return s, q


def test_factor_damped_hessian_buffered_path_matches_reference():
    generator = torch.Generator().manual_seed(11)
    columns = 192
    x = torch.randn(64, columns, generator=generator)
    hessian = x.T @ x / 32.0 + 0.1 * torch.eye(columns)
    # Exercise the dead-column placeholder branch.
    hessian[-1, :] = 0.0
    hessian[:, -1] = 0.0
    for device in DEVICES:
        _require_device(device)
        h = hessian.to(device)
        actual = _factor_damped_hessian(h, 0.02)
        expected = _reference_factor(h, 0.02)
        assert actual is not None
        assert torch.equal(actual, expected)

    bad = torch.eye(8)
    bad[0, 0] = -1.0
    assert _factor_damped_hessian(bad, 0.01) is None


def test_refine_scales_matches_reference_and_fp64_objective():
    for device in DEVICES:
        _require_device(device)
        rows, columns, groups = 1024, 2048, 64
        generator = torch.Generator().manual_seed(19)
        weight = torch.randn(rows, columns, generator=generator).to(device) * 0.5
        x = torch.randn(128, columns, generator=generator)
        hessian = (x.T @ x / 64.0 + 0.1 * torch.eye(columns)).to(device)
        drift = (torch.randn(128, columns, generator=generator).T @ x / 32.0).to(device)
        ranges = [(s, min(s + groups, columns)) for s in range(0, columns, groups)]
        group_of_column = torch.arange(columns, device=device) // groups
        scales = torch.rand(rows, len(ranges), generator=generator).to(device) * 0.1 + 0.05
        zeros = torch.randint(0, 16, (rows, len(ranges)), generator=generator).to(device)
        codes = torch.randint(0, 16, (rows, columns), generator=generator).to(device)

        refined, reconstruction, diagnostics = refine_scales(
            weight,
            hessian,
            drift,
            scales,
            zeros,
            codes,
            ranges,
            group_of_column,
            sweeps=2,
            value_limit=2.0,
        )
        expected_scales, expected_q = _reference_refine(
            weight,
            hessian,
            drift,
            scales,
            zeros,
            codes,
            ranges,
            sweeps=2,
            value_limit=2.0,
        )
        assert torch.equal(refined, expected_scales)
        assert torch.equal(reconstruction, expected_q)

        initial = torch.empty_like(weight)
        for group, (start, end) in enumerate(ranges):
            initial[:, start:end] = scales[:, group : group + 1] * (codes[:, start:end] - zeros[:, group : group + 1])
        oracle_before = _fp64_objective(weight, hessian, drift, initial)
        oracle_after = _fp64_objective(weight, hessian, drift, reconstruction)
        assert diagnostics["objective_before"] == pytest.approx(oracle_before, rel=1e-5, abs=1e-3)
        assert diagnostics["objective_after"] == pytest.approx(oracle_after, rel=1e-5, abs=1e-3)
        assert diagnostics["objective_after"] <= diagnostics["objective_before"] + 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_stage1_peak_bounded(device):
    _require_device(device)
    weight, hessian, _drift, ranges, _map = _inputs(device)
    _out, peak = _measure(
        lambda: fit_stage1_grid(weight, hessian, ranges, bits=4, sym=False, literal=False, beta_steps=5),
        inputs=(weight, hessian),
    )
    assert peak <= 4 * _MIB


@pytest.mark.parametrize("device", DEVICES)
def test_assign_codes_peak_bounded_and_recon_optional(device):
    _require_device(device)
    weight, hessian, _drift, ranges, group_of_column = _inputs(device)
    grid = fit_stage1_grid(weight, hessian, ranges, bits=4, sym=False, literal=False, beta_steps=5)
    (codes, recon, _diag), peak = _measure(
        lambda: assign_codes_gptq(
            weight,
            hessian,
            grid.scales,
            grid.zeros,
            group_of_column,
            bits=4,
            damp_percent=0.01,
            blocksize=128,
        ),
        inputs=(weight, hessian, grid.scales, grid.zeros, group_of_column),
    )
    assert peak <= 72 * _MIB
    (codes_skip, recon_skip, _diag2), _ = _measure(
        lambda: tsgo_mod._assign_codes_gptq(
            weight,
            hessian,
            grid.scales,
            grid.zeros,
            group_of_column,
            bits=4,
            damp_percent=0.01,
            blocksize=128,
            need_recon=False,
        ),
        inputs=(weight, hessian, grid.scales, grid.zeros, group_of_column),
    )
    assert recon_skip is None
    assert torch.equal(codes, codes_skip)
    assert recon.shape == weight.shape


@pytest.mark.parametrize("device", DEVICES)
def test_refine_scales_peak_bounded(device):
    _require_device(device)
    weight, hessian, drift, ranges, group_of_column = _inputs(device)
    grid = fit_stage1_grid(weight, hessian, ranges, bits=4, sym=False, literal=False, beta_steps=5)
    codes = assign_codes_gptq(
        weight,
        hessian,
        grid.scales,
        grid.zeros,
        group_of_column,
        bits=4,
        damp_percent=0.01,
        blocksize=128,
    )[0]
    _out, peak = _measure(
        lambda: refine_scales(
            weight,
            hessian,
            drift,
            grid.scales,
            grid.zeros,
            codes,
            ranges,
            group_of_column,
            sweeps=1,
        ),
        inputs=(
            weight,
            hessian,
            drift,
            grid.scales,
            grid.zeros,
            codes,
            group_of_column,
        ),
    )
    assert peak <= 40 * _MIB


@pytest.mark.parametrize("device", DEVICES)
def test_task_peak_bounded_and_loss_oracle(device):
    _require_device(device)
    rows, columns = 1024, 2048
    generator = torch.Generator().manual_seed(4321)
    layer = nn.Linear(columns, rows, bias=False, device=device, dtype=torch.float32)
    with torch.no_grad():
        layer.weight.copy_(torch.randn((rows, columns), generator=generator).to(device))
    x = torch.randn((64, columns), generator=generator).to(device)
    named = NamedModule(layer, "proj", "model.layers.0.proj", 0)
    config = TSGOConfig(
        bits=4,
        group_size=128,
        desc_act=False,
        offload=OffloadConfig(enabled=False),
        beta_steps=5,
        sweeps=1,
        use_drift=False,
    )

    def run():
        task = TSGO(named, config)
        task.quantizer.configure(perchannel=True)
        task.add_batch(x, None)
        return task.quantize(blocksize=128)

    out, peak = _measure(run, inputs=(layer.weight, x))
    assert peak <= 64 * _MIB
    replay, scales, zeros, g_idx = out[:4]
    assert replay.shape == layer.weight.shape
    assert torch.isfinite(scales).all() and torch.isfinite(zeros).all()
    assert g_idx.shape == (columns,)
    # Independent FP64 calibration loss: H = (2 / N) X^T X.
    h64 = (2.0 / x.shape[0]) * (x.double().T @ x.double())
    error = replay.double() - layer.weight.detach().double()
    expected_loss = float(0.5 * torch.sum((error @ h64) * error))
    assert out[5] == pytest.approx(expected_loss, rel=1e-5, abs=1e-4)


def test_chunked_validation_catches_late_chunk_anomalies():
    bad_finite = torch.zeros((2048, 1024))
    bad_finite[-1, -1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        tsgo_mod._validate_finite(bad_finite, "weight")
    bad_inf = torch.zeros((2048, 1024))
    bad_inf[-1, -1] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        tsgo_mod._validate_finite(bad_inf, "weight")
    weight = torch.zeros((2, 4))
    hessian = torch.eye(4)
    scales = torch.ones((2, 2))
    zeros = torch.zeros((2, 2))
    codes = torch.ones((2, 4))
    codes[-1, -1] = 1.5
    with pytest.raises(ValueError, match="integer-valued"):
        refine_scales(
            weight,
            hessian,
            None,
            scales,
            zeros,
            codes,
            [(0, 2), (2, 4)],
            torch.tensor([0, 0, 1, 1]),
        )


def test_cuda_peak_bounded():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    weight, hessian, drift, ranges, group_of_column = _inputs("cuda")
    grid = fit_stage1_grid(weight, hessian, ranges, bits=4, sym=False, literal=False, beta_steps=5)
    stage1 = measure_peak_memory(
        lambda: fit_stage1_grid(
            weight, hessian, ranges, bits=4, sym=False, literal=False, beta_steps=5
        ),
        baseline_matmul_shapes=[((2048, 128), (128, 128), torch.float32)],
        device="cuda",
    )
    stage1.assert_within(4 * _MIB, label="TSGO stage1")

    def assign():
        return assign_codes_gptq(
            weight,
            hessian,
            grid.scales,
            grid.zeros,
            group_of_column,
            bits=4,
            damp_percent=0.01,
            blocksize=128,
        )

    codes = assign()[0]
    assign_report = measure_peak_memory(
        assign,
        baseline_matmul_shapes=[((2048, 128), (128, 1920), torch.float32)],
        device="cuda",
    )
    assign_report.assert_within(40 * _MIB, label="TSGO assign_codes_gptq")

    def refine():
        return refine_scales(
            weight,
            hessian,
            drift,
            grid.scales,
            grid.zeros,
            codes,
            ranges,
            group_of_column,
            sweeps=1,
        )

    refine_report = measure_peak_memory(
        refine,
        baseline_matmul_shapes=[((512, 2048), (2048, 2048), torch.float32)],
        device="cuda",
    )
    refine_report.assert_within(24 * _MIB, label="TSGO refine_scales")
