# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded Paro rotation fallback scratch and parity regressions.

The unfused Paro rotation used to allocate full activation-width FP32/FP64
work planes and a full copy for every Givens stage.  These tests pin the
row-tiled fallback, its exact parity with the independent reference, padding
and autograd behavior, and CPU/CUDA peak live memory.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.utils.paro import (
    apply_paro_rotation,
    apply_paro_rotation_reference,
    apply_paro_rotation_vectorized,
    build_identity_rotation_buffers,
)


MIB = 1024 * 1024
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm accelerator required")


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live storage bytes produced during one call."""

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
        self.peak = max(self.peak, self.live_bytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _rotation_case(device, dtype, *, rows, hidden, group_size, krot, with_scales=True):
    pairs, theta, scales = build_identity_rotation_buffers(
        in_features=hidden,
        group_size=group_size,
        krot=krot,
        dtype=dtype,
        device=device,
    )
    theta.normal_()
    scales.uniform_(0.5, 1.5)
    x = torch.randn(rows, hidden, dtype=dtype, device=device)
    return x, pairs, theta, (scales if with_scales else None)


def _cpu_peak(fn, inputs):
    for _ in range(2):
        out = fn()
        del out
    with _LiveBytesProbe(ignore=inputs) as probe:
        out = fn()
    del out
    return probe.peak


def _cuda_peak(fn):
    for _ in range(2):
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
    torch.cuda.synchronize()
    return peak


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("with_scales", [True, False])
def test_paro_rotation_fallback_matches_reference_cpu(dtype, group_size, with_scales):
    torch.manual_seed(17)
    x, pairs, theta, scales = _rotation_case(
        torch.device("cpu"),
        dtype,
        rows=7,
        hidden=256,
        group_size=group_size,
        krot=4,
        with_scales=with_scales,
    )
    expected = apply_paro_rotation_reference(x, pairs, theta, scales=scales, group_size=group_size)
    actual = apply_paro_rotation(x, pairs, theta, scales=scales, group_size=group_size)
    assert actual.dtype == x.dtype
    assert torch.equal(actual, expected)


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_paro_rotation_fallback_matches_reference_cuda(dtype, group_size):
    torch.manual_seed(19)
    device = torch.device("cuda", torch.cuda.current_device())
    x, pairs, theta, scales = _rotation_case(
        device,
        dtype,
        rows=2 * 3,
        hidden=256,
        group_size=group_size,
        krot=4,
    )
    x = x.reshape(2, 3, 256)
    expected = apply_paro_rotation_reference(x, pairs, theta, scales=scales, group_size=group_size)
    actual = apply_paro_rotation(x, pairs, theta, scales=scales, group_size=group_size)
    assert actual.shape == x.shape
    assert actual.dtype == x.dtype
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_paro_rotation_fallback_handles_padded_pairs(device_type):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm accelerator required")
    torch.manual_seed(23)
    device = torch.device(device_type)
    hidden, group_size, krot, rows = 512, 64, 4, 9
    x, pairs, theta, scales = _rotation_case(
        device,
        torch.float16,
        rows=rows,
        hidden=hidden,
        group_size=group_size,
        krot=krot,
    )

    # Rotation row 1 is fully padded; rotation row 2 pads only group 0.
    pairs[1] = -1
    theta[1] = 0
    pairs[2, :group_size] = -1
    theta[2, : group_size // 2] = 0

    # The independent reference needs explicit identity pairs for padding.
    reference_pairs = pairs.clone()
    reference_pairs[1] = 0
    reference_pairs[2, :group_size] = 0
    expected = apply_paro_rotation_reference(x, reference_pairs, theta, scales=scales, group_size=group_size)
    actual = apply_paro_rotation(x, pairs, theta, scales=scales, group_size=group_size)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_paro_rotation_fallback_autograd_matches_reference(device_type, dtype):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm accelerator required")
    torch.manual_seed(29)
    device = torch.device(device_type)
    x, pairs, theta, scales = _rotation_case(
        device,
        dtype,
        rows=7,
        hidden=128,
        group_size=64,
        krot=4,
    )

    def _run(rotate):
        x_in = x.detach().clone().requires_grad_(True)
        theta_in = theta.detach().clone().requires_grad_(True)
        scales_in = scales.detach().clone().requires_grad_(True)
        out = rotate(x_in, theta_in, scales_in)
        grads = torch.autograd.grad(out.float().sum(), (x_in, theta_in, scales_in))
        return out, grads

    actual, actual_grads = _run(lambda a, b, c: apply_paro_rotation_vectorized(a, pairs, b, scales=c, group_size=64))
    expected, expected_grads = _run(
        lambda a, b, c: apply_paro_rotation_reference(a, pairs, b, scales=c, group_size=64)
    )
    assert torch.equal(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert torch.equal(actual_grad, expected_grad)


@pytest.mark.parametrize("rows", [512, 513, 1025])
def test_paro_rotation_fallback_row_tiles_match_reference(rows):
    torch.manual_seed(31)
    x, pairs, theta, scales = _rotation_case(
        torch.device("cpu"),
        torch.float16,
        rows=rows,
        hidden=4096,
        group_size=64,
        krot=2,
    )
    expected = apply_paro_rotation_reference(x, pairs, theta, scales=scales, group_size=64)
    actual = apply_paro_rotation(
        x,
        pairs,
        theta,
        scales=scales,
        group_size=64,
    )
    assert torch.equal(actual, expected)


def test_paro_rotation_fallback_cpu_peak_bounded():
    torch.manual_seed(37)
    x, pairs, theta, scales = _rotation_case(
        torch.device("cpu"),
        torch.float16,
        rows=4096,
        hidden=4096,
        group_size=64,
        krot=4,
    )

    def _rotate():
        return apply_paro_rotation(
            x,
            pairs,
            theta,
            scales,
            group_size=64,
        )

    with torch.no_grad():
        peak = _cpu_peak(_rotate, (x, pairs, theta, scales))
    assert peak < 100 * MIB, f"Paro rotation fallback peak {peak / MIB:.1f} MiB exceeded 100 MiB"


@requires_cuda
@pytest.mark.cuda
def test_paro_rotation_fallback_cuda_peak_bounded():
    torch.manual_seed(41)
    device = torch.device("cuda", torch.cuda.current_device())
    x, pairs, theta, scales = _rotation_case(
        device,
        torch.float16,
        rows=8192,
        hidden=4096,
        group_size=64,
        krot=4,
    )

    def _rotate():
        return apply_paro_rotation(
            x,
            pairs,
            theta,
            scales,
            group_size=64,
        )

    with torch.no_grad():
        peak = _cuda_peak(_rotate)
    assert peak < 160 * MIB, f"Paro rotation fallback CUDA peak {peak / MIB:.1f} MiB exceeded 160 MiB"


def test_paro_rotation_fallback_tile_scratch_bounded_cpu():
    torch.manual_seed(53)
    rows, hidden = 2048, 4096
    x, pairs, theta, scales = _rotation_case(
        torch.device("cpu"),
        torch.float16,
        rows=rows,
        hidden=hidden,
        group_size=64,
        krot=4,
    )

    def _rotate():
        return apply_paro_rotation(x, pairs, theta, scales, group_size=64)

    with torch.no_grad():
        peak = _cpu_peak(_rotate, (x, pairs, theta, scales))
    scratch = peak - rows * hidden * x.element_size()
    assert scratch < 30 * MIB, f"Paro rotation fallback tile scratch {scratch / MIB:.1f} MiB exceeded 30 MiB"


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("rows", [2048, 8192])
def test_paro_rotation_fallback_tile_scratch_bounded_cuda(rows):
    torch.manual_seed(59)
    hidden = 4096
    device = torch.device("cuda", torch.cuda.current_device())
    x, pairs, theta, scales = _rotation_case(
        device,
        torch.float16,
        rows=rows,
        hidden=hidden,
        group_size=64,
        krot=4,
    )

    def _rotate():
        return apply_paro_rotation(x, pairs, theta, scales, group_size=64)

    with torch.no_grad():
        peak = _cuda_peak(_rotate)
    scratch = peak - rows * hidden * x.element_size()
    assert scratch < 30 * MIB, f"Paro rotation fallback tile scratch {scratch / MIB:.1f} MiB exceeded 30 MiB"


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize(
    "rows,limit_mib",
    [(1, 0.20), (4, 0.35), (8, 0.55), (16, 0.95)],
)
def test_paro_rotation_fallback_decode_scratch_bounded_cuda(rows, limit_mib):
    torch.manual_seed(61)
    hidden = 4096
    device = torch.device("cuda", torch.cuda.current_device())
    x, pairs, theta, scales = _rotation_case(
        device,
        torch.float16,
        rows=rows,
        hidden=hidden,
        group_size=64,
        krot=4,
    )

    def _rotate():
        return apply_paro_rotation(x, pairs, theta, scales, group_size=64)

    with torch.no_grad():
        peak = _cuda_peak(_rotate)
    scratch = peak - rows * hidden * x.element_size()
    assert scratch < limit_mib * MIB, (
        f"Paro rotation fallback decode scratch {scratch / MIB:.3f} MiB exceeded {limit_mib} MiB"
    )


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("with_scales", [True, False])
def test_paro_rotation_fallback_inference_does_not_mutate_inputs(device_type, dtype, with_scales):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm accelerator required")
    torch.manual_seed(67)
    device = torch.device(device_type)
    x, pairs, theta, scales = _rotation_case(
        device,
        dtype,
        rows=9,
        hidden=256,
        group_size=64,
        krot=4,
        with_scales=with_scales,
    )
    x_before = x.clone()
    scales_before = None if scales is None else scales.clone()

    with torch.no_grad():
        actual = apply_paro_rotation(x, pairs, theta, scales, group_size=64)

    assert torch.equal(x, x_before)
    if scales_before is not None:
        assert torch.equal(scales, scales_before)
    assert actual.dtype == x.dtype and actual.shape == x.shape


def test_paro_compiled_cpu_fallback_matches_eager():
    torch.manual_seed(43)
    x, pairs, theta, _ = _rotation_case(
        torch.device("cpu"),
        torch.float16,
        rows=33,
        hidden=256,
        group_size=64,
        krot=4,
        with_scales=False,
    )

    def _run(x_in):
        return apply_paro_rotation_vectorized(x_in, pairs, theta, group_size=64)

    compiled = torch.compile(_run, backend="eager", fullgraph=True)
    expected = _run(x)
    actual = compiled(x)
    assert torch.equal(actual, expected)


@requires_cuda
@pytest.mark.cuda
def test_paro_cuda_graph_fallback_replays_changed_input():
    torch.manual_seed(47)
    device = torch.device("cuda", torch.cuda.current_device())
    x, pairs, theta, _ = _rotation_case(
        device,
        torch.float16,
        rows=32,
        hidden=256,
        group_size=64,
        krot=4,
        with_scales=False,
    )
    for _ in range(2):
        out = apply_paro_rotation(x, pairs, theta, group_size=64)
        del out
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = apply_paro_rotation(x, pairs, theta, group_size=64)
    torch.cuda.synchronize()

    x.copy_(torch.randn_like(x))
    graph.replay()
    torch.cuda.synchronize()
    expected = apply_paro_rotation(x, pairs, theta, group_size=64)
    assert torch.equal(captured, expected)
