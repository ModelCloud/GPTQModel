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
    apply_paro_rotation_autograd,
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


def _autograd_case(device, dtype, *, rows, hidden, group_size, krot, with_scales=True):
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
    upstream = torch.randn(rows, hidden, dtype=dtype, device=device)
    return x, pairs, theta, (scales if with_scales else None), upstream


def _run_autograd(fn, x, pairs, theta, scales, upstream, flags):
    x_in = x.clone().requires_grad_(flags[0])
    theta_in = theta.clone().requires_grad_(flags[1])
    scales_in = (
        None
        if scales is None
        else scales.clone().requires_grad_(flags[2])
    )
    out = fn(x_in, theta_in, scales_in)
    leaves = [
        tensor
        for tensor, flag in (
            (x_in, flags[0]),
            (theta_in, flags[1]),
            (scales_in, scales is not None and flags[2]),
        )
        if tensor is not None and flag
    ]
    grads = (
        torch.autograd.grad(out, leaves, grad_outputs=upstream, allow_unused=True)
        if leaves
        else ()
    )
    return out, grads


@pytest.mark.parametrize("group_size", [16, 64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("with_scales", [True, False])
@pytest.mark.parametrize(
    "flags",
    [(True, True, True), (True, False, False), (False, True, False), (True, True, False)],
)
def test_paro_rotation_autograd_fallback_matches_reference_cpu(
    dtype, with_scales, flags, group_size
):
    """Forward is bitwise identical and every gradient matches the reference."""
    torch.manual_seed(71)
    if dtype is torch.float64 and not with_scales:
        flags = (True, True, False)
    x, pairs, theta, scales, upstream = _autograd_case(
        torch.device("cpu"),
        dtype,
        rows=11,
        hidden=256,
        group_size=group_size,
        krot=4,
        with_scales=with_scales,
    )
    if scales is None:
        flags = (flags[0], flags[1], False)
    expected, expected_grads = _run_autograd(
        lambda a, b, c: apply_paro_rotation_reference(
            a, pairs, b, scales=c, group_size=group_size
        ),
        x, pairs, theta, scales, upstream, flags,
    )
    actual, actual_grads = _run_autograd(
        lambda a, b, c: apply_paro_rotation_autograd(
            a, pairs, b, scales=c, group_size=group_size
        ),
        x, pairs, theta, scales, upstream, flags,
    )
    assert torch.equal(actual, expected)
    tol = {
        torch.float64: 2e-6,
        torch.float32: 2e-5,
        torch.float16: 5e-3,
        torch.bfloat16: 2e-2,
    }[dtype]
    assert len(actual_grads) == len(expected_grads)
    for name, actual_grad, expected_grad in zip(
        ("x", "theta", "scales"), actual_grads, expected_grads
    ):
        assert actual_grad.dtype is expected_grad.dtype
        assert actual_grad.shape == expected_grad.shape
        torch.testing.assert_close(
            actual_grad, expected_grad, atol=tol, rtol=tol, msg=f"{name} gradient"
        )


def test_paro_rotation_autograd_fallback_padded_pairs_and_empty_rows():
    """Padded slots stay untouched and carry zero angle gradients; empty rows are safe."""
    torch.manual_seed(73)
    device = torch.device("cpu")
    group_size, krot, hidden = 16, 2, 16
    pairs, theta, scales = build_identity_rotation_buffers(
        in_features=hidden,
        group_size=group_size,
        krot=krot,
        dtype=torch.float32,
        device=device,
    )
    theta.normal_()
    pairs[1].fill_(-1)
    x = torch.randn(5, hidden, dtype=torch.float32)
    upstream = torch.randn(5, hidden, dtype=torch.float32)
    expected = apply_paro_rotation_vectorized(
        x, pairs, theta, scales=scales, group_size=group_size
    )
    x_in = x.clone().requires_grad_(True)
    theta_in = theta.clone().requires_grad_(True)
    scales_in = scales.clone().requires_grad_(True)
    actual = apply_paro_rotation_autograd(
        x_in, pairs, theta_in, scales=scales_in, group_size=group_size
    )
    assert torch.equal(actual.detach(), expected)
    gx, gt, gs = torch.autograd.grad(
        actual, (x_in, theta_in, scales_in), grad_outputs=upstream
    )
    reference_pairs = pairs.clone()
    reference_pairs[1] = torch.arange(group_size, dtype=torch.int16)
    reference_theta = theta.clone()
    reference_theta[1].zero_()
    x_ref = x.clone().requires_grad_(True)
    theta_ref = reference_theta.clone().requires_grad_(True)
    scales_ref = scales.clone().requires_grad_(True)
    reference = apply_paro_rotation_reference(
        x_ref, reference_pairs, theta_ref, scales=scales_ref, group_size=group_size
    )
    gx_ref, _gt_ref, gs_ref = torch.autograd.grad(
        reference, (x_ref, theta_ref, scales_ref), grad_outputs=upstream
    )
    torch.testing.assert_close(gx, gx_ref, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(gs, gs_ref, atol=2e-6, rtol=2e-6)
    assert torch.equal(gt[1], torch.zeros_like(gt[1]))

    empty_x = torch.empty(0, hidden, dtype=torch.float32, requires_grad=True)
    empty_theta = theta.clone()
    empty_theta.requires_grad_(True)
    empty_scales = scales.clone()
    empty_scales.requires_grad_(True)
    empty_out = apply_paro_rotation_autograd(
        empty_x, pairs, empty_theta, scales=empty_scales, group_size=group_size
    )
    assert empty_out.shape == (0, hidden)
    gx_e, gt_e, gs_e = torch.autograd.grad(
        empty_out,
        (empty_x, empty_theta, empty_scales),
        grad_outputs=torch.empty(0, hidden, dtype=torch.float32),
    )
    assert gx_e.shape == (0, hidden)
    assert torch.equal(gt_e, torch.zeros_like(theta))
    assert torch.equal(gs_e, torch.zeros_like(scales))


def test_paro_rotation_autograd_fallback_noncontiguous_and_zero_pairs():
    """Non-contiguous activations work; an empty pair set is identity scaling."""
    torch.manual_seed(79)
    hidden, rows = 128, 9
    pairs, theta, scales = build_identity_rotation_buffers(
        in_features=hidden,
        group_size=64,
        krot=2,
        dtype=torch.float32,
    )
    theta.normal_()
    x = torch.randn(hidden, rows, dtype=torch.float32).t()
    upstream = torch.randn(hidden, rows, dtype=torch.float32).t()
    assert not x.is_contiguous()
    assert not upstream.is_contiguous()

    x_ref = x.clone().requires_grad_(True)
    theta_ref = theta.clone().requires_grad_(True)
    scales_ref = scales.clone().requires_grad_(True)
    expected = apply_paro_rotation_reference(
        x_ref, pairs, theta_ref, scales=scales_ref, group_size=64
    )
    ex, et, es = torch.autograd.grad(
        expected, (x_ref, theta_ref, scales_ref), grad_outputs=upstream
    )

    x_in = x.clone().requires_grad_(True)
    theta_in = theta.clone().requires_grad_(True)
    scales_in = scales.clone().requires_grad_(True)
    actual = apply_paro_rotation_autograd(
        x_in, pairs, theta_in, scales=scales_in, group_size=64
    )
    ax, at, ass = torch.autograd.grad(
        actual, (x_in, theta_in, scales_in), grad_outputs=upstream
    )
    assert torch.equal(actual, expected)
    torch.testing.assert_close(ax, ex, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(at, et, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(ass, es, atol=2e-5, rtol=2e-5)

    empty_pairs = pairs[:0]
    empty_theta = theta[:0]
    x0 = torch.randn(3, hidden, dtype=torch.float32, requires_grad=True)
    t0 = empty_theta.clone().requires_grad_(True)
    s0 = scales.clone()
    s0.requires_grad_(True)
    actual0 = apply_paro_rotation_autograd(
        x0, empty_pairs, t0, scales=s0, group_size=64
    )
    gx0, gt0, gs0 = torch.autograd.grad(
        actual0, (x0, t0, s0), grad_outputs=torch.ones_like(actual0)
    )
    assert torch.equal(actual0, x0 * s0)
    torch.testing.assert_close(gx0, s0.view(1, -1).expand_as(x0), atol=0, rtol=0)
    assert gt0.numel() == 0
    torch.testing.assert_close(gs0, x0.sum(0).reshape_as(gs0), atol=1e-5, rtol=1e-5)


def _autograd_peak_case(device, dtype, rows, hidden, group_size=64, krot=8):
    pairs, theta, scales = build_identity_rotation_buffers(
        in_features=hidden,
        group_size=group_size,
        krot=krot,
        dtype=dtype,
        device=device,
    )
    theta.normal_()
    scales.uniform_(0.5, 1.5)
    x = torch.randn(rows, hidden, dtype=dtype, device=device).requires_grad_(True)
    theta.requires_grad_(True)
    scales.requires_grad_(True)
    upstream = torch.randn(rows, hidden, dtype=dtype, device=device)

    def run():
        out = apply_paro_rotation_autograd(
            x, pairs, theta, scales=scales, group_size=group_size
        )
        grads = torch.autograd.grad(out, (x, theta, scales), grad_outputs=upstream)
        del grads, out

    return run, (x, pairs, theta, scales, upstream)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_paro_rotation_autograd_fallback_cpu_peak_bounded(dtype):
    """The reference graph keeps a plane per stage; the bounded node does not."""
    torch.manual_seed(83)
    run, inputs = _autograd_peak_case(torch.device("cpu"), dtype, rows=1024, hidden=1024)
    peak = _cpu_peak(run, inputs)
    assert peak < 48 * MIB, f"autograd fallback peak {peak / MIB:.1f} MiB exceeded 48 MiB"


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_paro_rotation_autograd_fallback_cuda_peak_bounded(dtype):
    torch.manual_seed(89)
    device = torch.device("cuda", torch.cuda.current_device())
    run, _inputs = _autograd_peak_case(device, dtype, rows=512, hidden=2048)
    peak = _cuda_peak(run)
    assert peak < 48 * MIB, f"autograd fallback CUDA peak {peak / MIB:.1f} MiB exceeded 48 MiB"
