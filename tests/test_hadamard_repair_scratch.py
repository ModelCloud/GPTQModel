# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded scratch, bitwise parity and SM89 bf16 support for mixed Hadamard repair."""

import math
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.rotation import hadamard_utils as had
from tests.accelerator_gates import requires_nvidia_cuda


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live tensor storage allocated during one CPU call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self._peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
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
        self._peak = max(self._peak, self._live())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _cpu_peak_extra_mib(fn, ignore=()):
    probe = _LiveBytesProbe(ignore)
    with probe, torch.inference_mode():
        fn()
    return probe._peak / MIB


def _cuda_peak_extra_mib(fn):
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / MIB


def _mixed_inputs(device, dtype, width, rows, mode):
    factor, order = had.get_hadK(width)
    inner = width // order
    if mode == "finite":
        x = torch.randn(rows, width, device=device, dtype=torch.float32).to(dtype)
    else:
        exponent = {torch.float16: 15, torch.bfloat16: 127, torch.float32: 127}[dtype]
        row = (factor[0].double() * 2.0**exponent).repeat_interleave(inner)
        x = row.to(device=device, dtype=dtype).unsqueeze(0).repeat(rows, 1)
    return x, factor.to(device=device, dtype=dtype), order


def _legacy_mixed_repair(original, factor, result, scale):
    """The full-plane FP64 recovery this change replaces with bounded tiles."""
    finite = torch.isfinite(result)
    if bool(finite.all()):
        return result
    wide = had._TorchHadamardTransform.hadamard_transform(original.double(), scale)
    recovered = (factor.to(wide) @ wide).to(result.dtype)
    return torch.where(finite, result, recovered)


@pytest.mark.parametrize(
    ("dtype", "mode", "bound"),
    [
        (torch.float16, "finite", 38.0),
        (torch.float16, "overflow", 90.0),
        (torch.float32, "finite", 43.0),
        (torch.float32, "overflow", 105.0),
    ],
)
def test_cpu_mixed_repair_peak_is_bounded(dtype, mode, bound):
    x, factor, order = _mixed_inputs("cpu", dtype, 5120, 1024, mode)
    peak = _cpu_peak_extra_mib(
        lambda: had.apply_online_hadamard(x, True, False, factor, order),
        ignore=(x, factor),
    )
    assert peak <= bound, f"mixed repair CPU peak {peak:.1f} MiB exceeds {bound} MiB"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("mode", ["finite", "overflow"])
def test_cpu_mixed_repair_matches_full_plane_reference_bitwise(dtype, mode):
    width = 5120
    rows = 600  # forces more than one bounded repair tile
    x, factor, order = _mixed_inputs("cpu", dtype, width, rows, mode)
    expected = had.apply_online_hadamard(x, True, False, factor, order)
    assert expected.dtype == dtype and expected.shape == x.shape

    # Build the expected repaired plane independently through the full FP64
    # plane formulation the tiled fallback replaces.
    scale = had._online_hadamard_scale(width, torch.get_default_dtype())
    original = x.reshape(-1, order, width // order).contiguous()
    transformed = had._TorchHadamardTransform.hadamard_transform(original, scale)
    with torch.autocast(transformed.device.type, enabled=False):
        factor_local = factor.to(transformed)
        result = factor_local @ transformed
        del transformed
        reference = _legacy_mixed_repair(original, factor_local, result, scale)
    reference = reference.reshape(x.shape)
    assert torch.equal(expected, reference)
    if mode == "overflow":
        assert not torch.isfinite(expected).all()


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
def test_cuda_fallback_repair_peak_is_bounded(monkeypatch):
    from gptqmodel_torch import hadamard_cuda

    calls = []

    def disable_native(*args, **kwargs):
        calls.append(args)
        return None

    monkeypatch.setattr(hadamard_cuda, "repair_mixed_output", disable_native)
    x, factor, order = _mixed_inputs("cuda", torch.float16, 5120, 2048, "overflow")
    peak = _cuda_peak_extra_mib(
        lambda: had.apply_online_hadamard(x, True, False, factor, order)
    )
    assert calls, "native repair must be offered before the fallback runs"
    assert peak <= 130.0, f"CUDA fallback repair peak {peak:.1f} MiB exceeds 130 MiB"


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
def test_cuda_fallback_repair_matches_full_plane_reference_bitwise(monkeypatch):
    from gptqmodel_torch import hadamard_cuda

    monkeypatch.setattr(hadamard_cuda, "repair_mixed_output", lambda *a, **k: None)
    x, factor, order = _mixed_inputs("cuda", torch.float16, 5120, 600, "overflow")
    actual = had.apply_online_hadamard(x, True, False, factor, order)

    scale = had._online_hadamard_scale(5120, torch.get_default_dtype())
    original = x.reshape(-1, order, 5120 // order).contiguous()
    transformed = had._TorchHadamardTransform.hadamard_transform(original, scale)
    with torch.autocast(transformed.device.type, enabled=False):
        factor_local = factor.to(transformed)
        result = factor_local @ transformed
        del transformed
        reference = _legacy_mixed_repair(original, factor_local, result, scale)
    reference = reference.reshape(x.shape)
    assert torch.equal(actual, reference)


@pytest.mark.skipif(
    not (requires_nvidia_cuda() and torch.cuda.is_bf16_supported()),
    reason="requires NVIDIA CUDA with BF16 support",
)
def test_cuda_bf16_mixed_repair_matches_oracle():
    width = 768
    factor, order = had.get_hadK(width)
    inner = width // order
    large = (factor[0].double() * 2.0**127).repeat_interleave(inner)
    ordinary = (factor[1].double() * 0.25).repeat_interleave(inner)
    x = torch.stack((large, ordinary)).to(device="cuda", dtype=torch.bfloat16)
    actual = had.apply_online_hadamard(
        x, True, False, factor.to(device="cuda", dtype=torch.bfloat16), order
    ).reshape(2, order, inner).cpu()

    expected = torch.zeros((2, order, inner), dtype=torch.float64)
    scale = math.sqrt(width) ** -1
    expected[0, 0, 0] = 2.0**127 * width * scale
    expected[1, 1, 0] = 0.25 * width * scale
    assert torch.isposinf(actual[0, 0, 0])
    assert not torch.isnan(actual).any()
    torch.testing.assert_close(actual[0], expected[0].to(torch.bfloat16), rtol=0, atol=0)
    torch.testing.assert_close(
        actual[1], expected[1].to(torch.bfloat16), rtol=2 * torch.finfo(torch.bfloat16).eps, atol=0
    )
