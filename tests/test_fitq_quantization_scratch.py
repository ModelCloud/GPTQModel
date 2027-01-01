# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded FITQ quantization-time scratch and independent numerical controls."""

from __future__ import annotations

import math
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import FITQConfig
from gptqmodel.quantization import fitq as fitq_quant
from gptqmodel.quantization import fitq_codec as codec


MIB = 1 << 20


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes allocated after the ignored inputs."""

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
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
            del self._refs[ptr]

    def _live(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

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
        self.peak = max(self.peak, self._live())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _hadamard_matrix(block: int) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < block:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return h / math.sqrt(block)


def _rotation_matrix(signs: torch.Tensor, block: int) -> torch.Tensor:
    signs = signs.to(torch.float64)
    width = signs.numel()
    h = torch.zeros((width, width), dtype=torch.float64, device=signs.device)
    block_h = _hadamard_matrix(block).to(signs.device)
    for start in range(0, width, block):
        h[start : start + block, start : start + block] = block_h
    return torch.diag(signs) @ h


def _device(name: str) -> str:
    if name == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return name


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_fitq_rotation_matches_dense_oracle_and_bounds_scratch(device_name):
    device = _device(device_name)
    generator = torch.Generator().manual_seed(4101)
    weight = torch.randn(48, 96, generator=generator, dtype=torch.float64).to(device)
    sign_in = codec.random_signs(96, 1, device=device).double()
    sign_out = codec.random_signs(48, 2, device=device).double()

    rotated = codec.to_rotated_basis(weight, sign_in, 32, sign_out, 16)
    rot_in = _rotation_matrix(sign_in, 32)
    rot_out = _rotation_matrix(sign_out, 16)
    expected = rot_out.T @ weight @ rot_in
    assert float((rotated - expected).norm() / expected.norm()) < 1e-6
    restored = codec.from_rotated_basis(rotated, sign_in, 32, sign_out, 16)
    assert float((restored - weight).norm() / weight.norm()) < 1e-6

    rows = columns = 2048
    weight = torch.randn(rows, columns, generator=generator).to(device)
    sign_in = codec.random_signs(columns, 11, device=device)
    sign_out = codec.random_signs(rows, 17, device=device)
    forward = _LiveBytesProbe(ignore=(weight, sign_in, sign_out))
    with forward:
        rotated = codec.to_rotated_basis(weight, sign_in, 2048, sign_out, 128)
    assert forward.peak < 36 * MIB, f"forward rotation held {forward.peak / MIB:.1f} MiB"

    inverse = _LiveBytesProbe(ignore=(rotated, sign_in, sign_out))
    with inverse:
        restored = codec.from_rotated_basis(rotated, sign_in, 2048, sign_out, 128)
    assert inverse.peak < 36 * MIB, f"inverse rotation held {inverse.peak / MIB:.1f} MiB"
    assert float((restored - weight).norm() / weight.norm()) < 1e-5


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_fitq_hessian_rotation_matches_dense_oracle_and_bounds_scratch(device_name):
    device = _device(device_name)
    generator = torch.Generator().manual_seed(4117)
    hessian = torch.randn(64, 64, generator=generator, dtype=torch.float64).to(device)
    hessian = hessian @ hessian.t() + torch.eye(64, dtype=torch.float64, device=device)
    signs = codec.random_signs(64, 3, device=device).double()
    rotation = _rotation_matrix(signs, 64)
    expected = rotation.T @ hessian @ rotation
    actual = fitq_quant._rotate_input_hessian(hessian, signs, 64)
    assert float((actual - expected).norm() / expected.norm()) < 1e-6

    size = 2048
    hessian = torch.randn(size, size, generator=generator, dtype=torch.float64).to(device)
    signs = codec.random_signs(size, 7, device=device).double()
    probe = _LiveBytesProbe(ignore=(hessian, signs))
    with probe:
        fitq_quant._rotate_input_hessian(hessian, signs, size)
    assert probe.peak < 64 * MIB, f"hessian rotation held {probe.peak / MIB:.1f} MiB"


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_fitq_row_rms_matches_fp64_oracle_and_bounds_scratch(device_name):
    device = _device(device_name)
    generator = torch.Generator().manual_seed(4121)
    weight = torch.randn(2048, 2048, generator=generator).to(device)
    weight[0].zero_()
    weight[1] *= 1024.0
    probe = _LiveBytesProbe(ignore=(weight,))
    with probe:
        actual = fitq_quant._row_rms(weight)
    assert probe.peak < 12 * MIB, f"row RMS held {probe.peak / MIB:.1f} MiB"
    expected = torch.sqrt(weight.double().square().mean(dim=1)).float()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_fitq_hessian_error_delta_matches_oracle_and_bounds_scratch(device_name):
    device = _device(device_name)
    generator = torch.Generator().manual_seed(4131)
    rows, columns = 128, 256
    actual = torch.randn(rows, columns, generator=generator).to(device)
    expected = torch.randn(rows, columns, generator=generator).to(device)
    reference = torch.randn(rows, columns, generator=generator).to(device)
    a = torch.randn(columns, columns, generator=generator, dtype=torch.float64).to(device)
    hessian = a @ a.t() / columns + torch.eye(columns, dtype=torch.float64, device=device)
    error64 = (actual - expected).double()
    ref64 = reference.double()
    direct = float(((error64 @ hessian) * error64).sum() / ((ref64 @ hessian) * ref64).sum())
    value = fitq_quant.hessian_error_delta(actual, expected, hessian, reference)
    assert value == pytest.approx(direct, rel=1e-6)
    legacy = fitq_quant.hessian_error(actual - expected, hessian, reference)
    assert value == pytest.approx(legacy, rel=1e-12)

    size = 1024
    actual = torch.randn(size, size, generator=generator).to(device)
    expected = torch.randn(size, size, generator=generator).to(device)
    a = torch.randn(size, size, generator=generator, dtype=torch.float64).to(device)
    hessian = a @ a.t() / size + torch.eye(size, dtype=torch.float64, device=device)
    probe = _LiveBytesProbe(ignore=(actual, expected, hessian))
    with probe:
        fitq_quant.hessian_error_delta(actual, expected, hessian, expected)
    assert probe.peak < 24 * MIB, f"hessian delta score held {probe.peak / MIB:.1f} MiB"


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_fitq_weight_error_matches_fp64_oracle_and_bounds_scratch(device_name):
    device = _device(device_name)
    generator = torch.Generator().manual_seed(4141)
    rows, columns = 128, 256
    quantized = torch.randn(rows, columns, generator=generator).to(torch.float16).to(device)
    weight = torch.randn(rows, columns, generator=generator).to(torch.float16).to(device)
    q64 = quantized.double()
    w64 = weight.double()
    direct = float((q64 - w64).square().sum() / w64.square().sum().clamp_min(1e-300))
    value = fitq_quant._weight_relative_error(quantized, weight)
    assert value == pytest.approx(direct, rel=1e-6)

    size = 2048
    quantized = torch.randn(size, size, generator=generator).to(torch.float16).to(device)
    weight = torch.randn(size, size, generator=generator).to(torch.float16).to(device)
    probe = _LiveBytesProbe(ignore=(quantized, weight))
    with probe:
        fitq_quant._weight_relative_error(quantized, weight)
    assert probe.peak < 40 * MIB, f"weight relative error held {probe.peak / MIB:.1f} MiB"


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_fitq_refit_row_scales_bounds_scratch(device_name):
    device = _device(device_name)
    generator = torch.Generator().manual_seed(4151)
    rows = columns = 1024
    weight = torch.randn(rows, columns, generator=generator).to(torch.float64).to(device)
    decoded = weight * 0.5
    s_row = torch.full((rows,), 0.5, dtype=torch.float16, device=device)
    hessian = torch.eye(columns, dtype=torch.float64, device=device)
    probe = _LiveBytesProbe(ignore=(weight, decoded, s_row, hessian))
    with probe:
        fit = fitq_quant.refit_row_scales(weight, decoded, s_row, hessian)
    assert probe.peak < 16 * MIB, f"row-scale refit held {probe.peak / MIB:.1f} MiB"
    assert fit.shape == (rows,) and bool(torch.isfinite(fit).all())
    assert bool((fit > 0).all())


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_fitq_proxy_score_bounds_scratch_and_matches_oracle(monkeypatch, device_name):
    device = _device(device_name)
    generator = torch.Generator().manual_seed(4161)
    rows = columns = 1024
    weight = torch.randn(rows, columns, generator=generator).to(device)
    decoded = weight * 0.5
    s_row = torch.full((rows,), 0.5, dtype=torch.float16, device=device)
    diagonal = torch.rand(columns, generator=generator).to(torch.float32).to(device)
    code = codec.get_code("t4")

    def fake_ldlq(*args, **kwargs):
        return None, decoded

    monkeypatch.setattr(fitq_quant, "fitq_ldlq", fake_ldlq)
    probe = _LiveBytesProbe(ignore=(weight, decoded, diagonal))
    with probe:
        value = fitq_quant._proxy_scale_error(
            weight, None, s_row, code, code.default_unit, 4, diagonal, None
        )
    assert probe.peak < 8 * MIB, f"proxy score held {probe.peak / MIB:.1f} MiB"
    delta64 = (decoded - weight).double()
    expected = float((delta64.square() * diagonal.double()).sum())
    assert value == pytest.approx(expected, rel=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fitq_quantize_weight_peak_is_bounded():
    device = "cuda"
    size = 2048
    generator = torch.Generator(device=device).manual_seed(4171)
    weight = torch.randn(size, size, generator=generator, device=device, dtype=torch.float16) * 0.05
    a = torch.randn(size, size, device=device)
    hessian = a @ a.t() / size + torch.eye(size, device=device)
    del a
    layer = torch.nn.Linear(size, size, bias=False, device=device, dtype=torch.float16)
    quantizer = fitq_quant.FITQ(
        layer,
        FITQConfig(bits=4, keep=16, scale_grid=(1.0,), refit_scales=False),
        bits=4,
    )
    quantizer.nsamples = 100
    quantizer.expected_nsamples = 100
    probe = _LiveBytesProbe(ignore=(weight, hessian))
    with probe:
        result, error = quantizer.quantize_weight(weight, hessian, owns_hessian=False)
    assert probe.peak < 180 * MIB, f"FITQ quantize_weight held {probe.peak / MIB:.1f} MiB"
    assert math.isfinite(error) and error >= 0
    assert bool(torch.isfinite(result.quantized_weight).all())
    assert 0 < result.stats["weight_relative_error"] < 0.3
