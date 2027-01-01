# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity and speed tests for the blocked Metal triangular solve."""

import time
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel_torch.linalg.solve_triangular import (
    _solve_batched_host,
    solve_triangular,
    solve_triangular_supported,
)
from tests.metal_linalg_helpers import SPEED_TOLERANCE, mx, rel, requires_metal


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live torch storage bytes allocated after the ignored inputs."""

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
        for pointer in [key for key, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[pointer]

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
            pointer = storage.data_ptr()
            if pointer in self._refs or pointer in self._ignore:
                continue
            self._refs[pointer] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def factor(n, *, upper=False, unit=False, batch=(), seed=0):
    """A well-conditioned triangular factor, so parity is about the solve."""

    generator = torch.Generator().manual_seed(seed)
    shape = tuple(batch) + (n, n)
    dense = torch.randn(shape, generator=generator)
    tri = (torch.triu(dense) if upper else torch.tril(dense)) * 0.01
    diagonal = torch.diagonal(tri, dim1=-2, dim2=-1)
    if unit:
        diagonal.zero_()
    else:
        diagonal.copy_(1.5 + torch.rand(diagonal.shape, generator=generator))
    return tri.to("mps")


def torch_ref(a, b, *, upper, unit, left=True):
    return torch.linalg.solve_triangular(
        a, b, upper=upper, unitriangular=unit, left=left
    )


def _best_ms(fn, *, warmup=3, iters=10):
    """Best-of-N wall time with a device sync on both sides of the region."""

    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    best = float("inf")
    for _ in range(iters):
        torch.mps.synchronize()
        start = time.perf_counter()
        fn()
        torch.mps.synchronize()
        best = min(best, time.perf_counter() - start)
    return best * 1e3


@requires_metal
@pytest.mark.parametrize("n", [256, 512])
@pytest.mark.parametrize(("k", "batch"), [(64, 16), (1024, 1)])
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("unit", [False, True])
def test_matches_float64_oracle(n, k, batch, upper, unit):
    a = factor(n, upper=upper, unit=unit, batch=(batch,), seed=n + k)
    b = torch.randn(batch, n, k, device="mps")

    actual = solve_triangular(a, b, upper=upper, unitriangular=unit)
    expected = torch_ref(
        a.cpu().double(), b.cpu().double(), upper=upper, unit=unit
    ).float()

    assert actual.shape == expected.shape
    assert rel(actual, expected) < 1e-5


@requires_metal
@pytest.mark.parametrize("n", [256, 384, 512])
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("unit", [False, True])
def test_matches_torch_float32(n, upper, unit):
    a = factor(n, upper=upper, unit=unit, batch=(8,), seed=n)
    b = torch.randn(8, n, 256, device="mps")

    actual = solve_triangular(a, b, upper=upper, unitriangular=unit)
    expected = torch_ref(a, b, upper=upper, unit=unit)

    assert rel(actual, expected) < 1e-5


@requires_metal
@pytest.mark.parametrize("upper", [False, True])
def test_batched_operands(upper):
    a = factor(256, upper=upper, batch=(2, 3), seed=7)
    b = torch.randn(2, 3, 256, 256, device="mps")

    assert solve_triangular_supported(a, b, upper=upper)
    actual = solve_triangular(a, b, upper=upper)
    expected = torch_ref(a, b, upper=upper, unit=False)

    assert actual.shape == (2, 3, 256, 256)
    assert rel(actual, expected) < 1e-5


@requires_metal
@pytest.mark.parametrize("upper", [False, True])
def test_left_false_matches_torch(upper):
    a = factor(256, upper=upper, seed=11)
    b = torch.randn(1024, 256, device="mps")

    assert solve_triangular_supported(a, b, upper=upper, left=False)
    actual = solve_triangular(a, b, upper=upper, left=False)
    expected = torch_ref(a, b, upper=upper, unit=False, left=False)

    assert actual.shape == (1024, 256)
    assert rel(actual, expected) < 1e-5


@requires_metal
def test_unitriangular_ignores_the_diagonal():
    a = factor(256, unit=True, seed=3)
    # A unit solve must not read these at all.
    a.diagonal().fill_(float("nan"))
    b = torch.randn(256, 1024, device="mps")

    actual = solve_triangular(a, b, unitriangular=True)
    expected = torch_ref(a, b, upper=False, unit=True)

    assert not torch.isnan(actual).any()
    assert rel(actual, expected) < 1e-5


@requires_metal
def test_inputs_are_not_mutated():
    a = factor(256, seed=5)
    b = torch.randn(256, 1024, device="mps")
    a_copy, b_copy = a.clone(), b.clone()

    solve_triangular(a, b)

    assert torch.equal(a, a_copy)
    assert torch.equal(b, b_copy)


@requires_metal
def test_supported_envelope():
    good = factor(256)
    wide = torch.randn(256, 1024, device="mps")
    assert solve_triangular_supported(good, wide)
    assert solve_triangular_supported(good, wide, unitriangular=True)
    assert solve_triangular_supported(good, torch.randn(1024, 256, device="mps"), left=False)

    # Size window.
    assert not solve_triangular_supported(factor(64), torch.randn(64, 1024, device="mps"))
    assert not solve_triangular_supported(factor(128), torch.randn(128, 1024, device="mps"))
    assert not solve_triangular_supported(factor(576), torch.randn(576, 1024, device="mps"))
    assert not solve_triangular_supported(factor(96), torch.randn(96, 1024, device="mps"))

    # Not enough RHS work for the launch overhead to pay back.
    assert not solve_triangular_supported(good, torch.randn(256, 4, device="mps"))
    assert not solve_triangular_supported(good, torch.randn(256, 64, device="mps"), left=False)

    # Dtype / device / layout / batch.
    assert not solve_triangular_supported(good.cpu().double(), wide.cpu().double())
    assert not solve_triangular_supported(good, wide.cpu().double())
    assert not solve_triangular_supported(good.cpu(), wide.cpu())
    assert not solve_triangular_supported(good, torch.randn(256, 2048, device="mps")[:, ::2])
    a2 = factor(256, batch=(2,), seed=9)
    assert not solve_triangular_supported(a2, torch.randn(3, 256, 1024, device="mps"))


@requires_metal
def test_outside_envelope_raises():
    a = factor(64)
    b = torch.randn(64, 1024, device="mps")
    with pytest.raises(ValueError):
        solve_triangular(a, b)


@requires_metal
def test_beats_native_torch_on_documented_shape():
    # Documented measured shape: n=256, k=1024, batch=8.  The perf branch
    # targets at least 6.36x over native torch here (<= 0.358 ms vs 2.275 ms).
    n, k, batch = 256, 1024, 8
    a = factor(n, batch=(batch,), seed=1)
    b = torch.randn(batch, n, k, device="mps")
    assert solve_triangular_supported(a, b)

    native = _best_ms(lambda: torch.linalg.solve_triangular(a, b, upper=False))
    metal = _best_ms(lambda: solve_triangular(a, b, upper=False))
    assert metal <= native, (
        f"Metal solve {metal:.3f} ms is slower than torch {native:.3f} ms"
    )
    speedup = native / metal
    assert speedup >= 6.36 * SPEED_TOLERANCE, (
        f"Metal solve {metal:.3f} ms is only {speedup:.2f}x faster than torch "
        f"{native:.3f} ms; the target is 6.36x (<= 0.358 ms)"
    )


# ---------------------------------------------------------------------------
# Host FP64 envelope (CPTC YAQA feedback)
# ---------------------------------------------------------------------------
#
# These cases run on the MLX CPU stream, so they need ``mlx.core`` but not an
# MPS device: ``tests.metal_linalg_helpers`` already skips the module when MLX
# is missing, and the host path itself only touches the CPU.


def qa_feedback_layout(width, tile, *, seed=0):
    """The exact CPTC YAQA operands: a permuted-view factor and right side.

    ``_solve_triangular(diagonal.mT, columns, upper=True)`` is called with
    ``columns`` as a permuted view of the contiguous ``width x width``
    Cholesky factor, which is what makes the naive ``.contiguous()`` a scatter.
    """

    generator = torch.Generator().manual_seed(seed)
    chol = torch.randn(width, width, generator=generator, dtype=torch.float64)
    chol = torch.tril(chol)
    chol.diagonal().add_(3.0)
    groups = width // tile
    diagonal = chol.reshape(groups, tile, groups, tile).diagonal(dim1=0, dim2=2).movedim(-1, 0)
    columns = chol.reshape(width, groups, tile).permute(1, 2, 0)
    return diagonal.mT, columns


@pytest.mark.parametrize(("width", "tile"), [(768, 16), (768, 8), (2048, 16), (2048, 8)])
def test_host_fp64_matches_torch_on_qa_layout(width, tile):
    a, b = qa_feedback_layout(width, tile)
    assert not b.is_contiguous()  # the permuted view is what makes this hard

    actual = solve_triangular(a, b, upper=True)
    expected = torch.linalg.solve_triangular(a, b, upper=True)

    assert actual.device.type == "cpu"
    assert actual.dtype is torch.float64
    assert actual.shape == expected.shape
    assert actual.is_contiguous()
    assert rel(actual, expected) < 1e-12


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize(("width", "tile"), [(768, 16), (2048, 8)])
def test_host_fp64_lower_and_upper_match_torch(upper, width, tile):
    generator = torch.Generator().manual_seed(11)
    chol = torch.randn(width, width, generator=generator, dtype=torch.float64)
    chol = torch.tril(chol)
    chol.diagonal().add_(3.0)
    groups = width // tile
    diagonal = chol.reshape(groups, tile, groups, tile).diagonal(dim1=0, dim2=2).movedim(-1, 0)
    a = diagonal.mT if upper else diagonal
    b = chol.reshape(width, groups, tile).permute(1, 2, 0)

    assert solve_triangular_supported(a, b, upper=upper)
    actual = solve_triangular(a, b, upper=upper)
    expected = torch.linalg.solve_triangular(a, b, upper=upper)

    assert rel(actual, expected) < 1e-12


def test_host_fp64_accepts_contiguous_operands():
    generator = torch.Generator().manual_seed(5)
    a = torch.triu(torch.randn(128, 16, 16, generator=generator, dtype=torch.float64))
    a.diagonal(dim1=-2, dim2=-1).add_(2.0)
    b = torch.randn(128, 16, 2048, generator=generator, dtype=torch.float64)

    assert solve_triangular_supported(a, b, upper=False)
    actual = solve_triangular(a, b, upper=False)
    expected = torch.linalg.solve_triangular(a, b, upper=False)
    assert rel(actual, expected) < 1e-12


def test_host_fp64_does_not_mutate_its_inputs():
    a, b = qa_feedback_layout(768, 16)
    a_copy, b_copy = a.clone(), b.clone()

    solve_triangular(a, b, upper=True)

    assert torch.equal(a, a_copy)
    assert torch.equal(b, b_copy)


def test_blocked_rows_contiguous_is_bit_identical():
    from gptqmodel_torch.linalg.solve_triangular import _blocked_rows_contiguous

    for width, tile in ((768, 16), (2048, 8)):
        _, b = qa_feedback_layout(width, tile)
        assert torch.equal(_blocked_rows_contiguous(b), b.contiguous())
        # A layout the fast path cannot reason about still lands on .contiguous().
        odd = b.transpose(0, 1)
        assert torch.equal(_blocked_rows_contiguous(odd), odd.contiguous())


def test_host_fp64_envelope_rejects_non_winning_shapes():
    from gptqmodel_torch.linalg.solve_triangular import host_fp64_supported

    def tri(batch, n):
        t = torch.triu(torch.randn(batch, n, n, dtype=torch.float64))
        t.diagonal(dim1=-2, dim2=-1).add_(2.0)
        return t

    # The 512-column YAQA call: 2 calls in the audit, measured ~1.0x, so torch
    # keeps it.
    assert not host_fp64_supported(tri(64, 8), torch.randn(64, 8, 512, dtype=torch.float64))
    # n = 32 measures 0.59-0.71x.
    assert not host_fp64_supported(tri(64, 32), torch.randn(64, 32, 2048, dtype=torch.float64))
    # Not enough batch to amortise two transfers.
    assert not host_fp64_supported(tri(4, 16), torch.randn(4, 16, 2048, dtype=torch.float64))
    # Thin-but-wide: below the element floor.
    assert not host_fp64_supported(tri(16, 8), torch.randn(16, 8, 640, dtype=torch.float64))
    # Only the left, non-unit, FP64, host form is advertised.
    assert not host_fp64_supported(tri(64, 16), torch.randn(64, 16, 2048, dtype=torch.float64), unitriangular=True)
    assert not host_fp64_supported(tri(64, 16), torch.randn(64, 2048, 16, dtype=torch.float64), left=False)
    assert not host_fp64_supported(tri(64, 16).float(), torch.randn(64, 16, 2048))
    # A CUDA/ROCm/NPU device never reaches MLX even with an FP64 dtype; this
    # host has no such device, so the CPU gate is asserted directly.
    assert host_fp64_supported(torch.triu(torch.randn(48, 16, 16, dtype=torch.float64)), torch.randn(48, 16, 768, dtype=torch.float64))


@pytest.mark.parametrize(("width", "tile"), [(768, 16), (2048, 16), (2048, 8)])
def test_host_fp64_is_not_slower_than_torch(width, tile):
    """The product gate: an exposed path must never lose to torch."""

    a, b = qa_feedback_layout(width, tile)
    assert solve_triangular_supported(a, b, upper=True)

    native = torch.linalg.solve_triangular
    metal = solve_triangular

    def best_of(fn, *, inner):
        best = float("inf")
        for _ in range(inner):
            start = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - start)
        return best

    # Interleave the two arms so a load spike cannot favour one of them.
    for _ in range(2):
        native(a, b, upper=True)
        metal(a, b, upper=True)
    native_best = metal_best = float("inf")
    for _ in range(6):
        native_best = min(native_best, best_of(lambda: native(a, b, upper=True), inner=20))
        metal_best = min(metal_best, best_of(lambda: metal(a, b, upper=True), inner=20))

    assert metal_best <= native_best, (
        f"host FP64 solve {metal_best * 1e3:.3f} ms is slower than torch "
        f"{native_best * 1e3:.3f} ms at width={width}, n={tile}"
    )


def test_host_fp64_solve_peak_is_bounded_for_the_qa_layout():
    """The host FP64 solve must not retain the staged operand beside the output.

    The QA right-hand side is a permuted view, so the fast path stages one
    contiguous torch copy before handing it to MLX.  The old code kept that
    copy alive while exporting the MLX solution through a second full-size
    torch buffer, peaking at two B-sized torch tensors.  The staged copy is
    dead once MLX owns the operand and the output is written straight into its
    final torch buffer, so only the output stays live on the torch side.
    """

    width, tile = 768, 16
    a, b = qa_feedback_layout(width, tile)
    a_before, b_before = a.clone(), b.clone()
    _solve_batched_host(a, b, upper=True)

    b_bytes = b.numel() * b.element_size()
    mx.reset_peak_memory()
    baseline = mx.get_active_memory()
    with _LiveBytesProbe(ignore=(a, b)) as probe:
        actual = _solve_batched_host(a, b, upper=True)
    mlx_peak = mx.get_peak_memory() - baseline

    assert torch.equal(a, a_before) and torch.equal(b, b_before)
    assert actual.shape == b.shape
    assert actual.dtype is torch.float64 and actual.device.type == "cpu"
    assert actual.is_contiguous()
    expected = torch.linalg.solve_triangular(a, b, upper=True)
    assert rel(actual, expected) < 1e-12

    # Two live torch planes (staged copy + output) measured 9.1 MiB on base;
    # the candidate keeps only the 4.5 MiB output.
    assert probe.peak <= int(1.25 * b_bytes), (
        f"torch live peak {probe.peak / 2**20:.1f} MiB exceeded "
        f"{1.25 * b_bytes / 2**20:.1f} MiB"
    )
    # The MLX operand and solution still coexist during the solve: a bounded
    # two-plane control that this change deliberately leaves unchanged.
    assert mlx_peak <= int(2.25 * b_bytes), (
        f"MLX peak {mlx_peak / 2**20:.1f} MiB exceeded "
        f"{2.25 * b_bytes / 2**20:.1f} MiB"
    )


def test_host_fp64_contiguous_control_keeps_one_output_plane():
    """A contiguous RHS has no staging copy and must stay on the same path."""

    batch, n, k = 16, 16, 768
    generator = torch.Generator().manual_seed(17)
    a = torch.triu(torch.randn(batch, n, n, generator=generator, dtype=torch.float64))
    a.diagonal(dim1=-2, dim2=-1).add_(2.0)
    b = torch.randn(batch, n, k, generator=generator, dtype=torch.float64)
    assert b.is_contiguous()

    b_bytes = b.numel() * b.element_size()
    with _LiveBytesProbe(ignore=(a, b)) as probe:
        actual = _solve_batched_host(a, b, upper=True)

    expected = torch.linalg.solve_triangular(a, b, upper=True)
    assert rel(actual, expected) < 1e-12
    assert probe.peak <= int(1.25 * b_bytes), (
        f"torch live peak {probe.peak / 2**20:.1f} MiB exceeded "
        f"{1.25 * b_bytes / 2**20:.1f} MiB"
    )
