# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak-scratch and bitwise regressions for the GPTQ/QQQ shrink-grid search.

The shrink grid keeps candidate order and the first-minimum tie break while
its candidate plane is chunked to the configured budget.  The GPU default is
bounded to a cache-sized chunk, and the per-row normalizer folds the candidate
axis in bounded row chunks instead of materializing a masked candidate grid.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.config import MSEConfig, QuantizeConfig
from gptqmodel.quantization.quantizer import (
    FitLimits,
    Quantizer,
    _mse_normalizer,
)


MIB = 1024 * 1024
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensors produced by Torch ops during one call."""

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


class _AmaxCounter(TorchDispatchMode):
    """Count candidate-axis normalizer reductions during one fit."""

    def __init__(self):
        super().__init__()
        self.amax_calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.amax.default:
            self.amax_calls += 1
        return func(*args, **(kwargs or {}))


def _bitwise_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if actual.numel() == 0:
        return True
    return torch.equal(
        actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
    )


def test_shrink_grid_default_budget_is_bounded_and_clip_stays_legacy():
    mse = MSEConfig(norm=2.0)
    assert mse.grid_budget_bytes(torch.device("cpu")) == 16 << 20
    assert mse.grid_budget_bytes(torch.device("cuda")) == 32 << 20
    # The AWQ clip grid keeps its previous 256 MiB GPU default.
    assert mse.clip_grid_budget_bytes(torch.device("cpu")) == 16 << 20
    assert mse.clip_grid_budget_bytes(torch.device("cuda")) == 256 << 20
    # Explicit budgets, including single-candidate chunking, are preserved.
    assert MSEConfig(norm=2.0, grid_budget=0).grid_budget_bytes(torch.device("cuda")) == 0
    assert (
        MSEConfig(norm=2.0, grid_budget=64 << 20).grid_budget_bytes(torch.device("cuda"))
        == 64 << 20
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scratch_bytes", [None, 3 * 96 * 5])
def test_mse_normalizer_matches_full_reference_and_does_not_mutate_input(device, scratch_bytes):
    torch.manual_seed(7)
    rows = 96
    values = torch.rand(80, rows, dtype=torch.float32, device=device).add_(0.125)
    values[0, :4] = 0.0
    values[1, :3] = float("nan")
    values[2, 3:7] = float("inf")
    values[3, 7:11] = float("-inf")
    values[4, :5] = -1.0
    values[5, :6] = 0.25
    values[-1, 11] = float("nan")
    values[:, 12:15] = 0.25
    values[-1, 12] = 1.0
    values[-1, 13] = 1.0 - torch.finfo(torch.float32).eps / 2
    values[-1, 14] = torch.finfo(torch.float32).max
    before = values.clone()
    options = {} if scratch_bytes is None else {"max_scratch_bytes": scratch_bytes}
    actual = _mse_normalizer(values, **options)
    expected = torch.where(
        torch.isfinite(values) & (values > 0),
        values,
        torch.full_like(values, float("inf")),
    ).amax(dim=0)
    usable = torch.isfinite(expected) & (expected > 0)
    expected = torch.where(usable, expected, torch.ones_like(expected))
    _, exponent = torch.frexp(expected)
    factor = torch.exp2(exponent.to(expected.dtype))
    expected = torch.where(torch.isfinite(factor) & (factor > 0), factor, expected)
    assert torch.equal(actual, expected)
    assert _bitwise_equal(values, before)


@pytest.mark.parametrize("scratch_bytes", [None, 4 * MIB, 8 * MIB])
def test_mse_normalizer_scratch_is_bounded_by_candidate_chunks(scratch_bytes):
    rows = 28672
    scales = torch.randn(160, rows, dtype=torch.float32)
    options = {} if scratch_bytes is None else {"max_scratch_bytes": scratch_bytes}
    with _LiveBytesProbe(ignore=[scales]) as probe:
        out = _mse_normalizer(scales, **options)
    assert out.shape == (rows,)
    # The chunk target includes the candidate mask and its masked values.
    # The reduction also keeps a few per-row vectors live.
    bound = (256 << 10 if scratch_bytes is None else scratch_bytes) + 6 * rows * scales.element_size()
    assert probe.peak <= bound, f"normalizer scratch {probe.peak / MIB:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_shrink_grid_normalizer_uses_workspace_sized_chunks(device):
    """A wide row group must not fold 80 candidates two at a time.

    The explicit 32 MiB search budget provides enough workspace to reduce the
    normalizer in a handful of chunks.  The old 256 KiB cap forced 40 chunks
    and 40 reductions for this shape, which is the latency regression.
    """

    torch.manual_seed(42)
    rows = 28672
    x = torch.randn(rows, 32, dtype=torch.float32, device=device)
    qcfg = QuantizeConfig(
        bits=4,
        group_size=32,
        sym=True,
        mse=MSEConfig(norm=2.0, grid_budget=32 << 20),
    )
    quantizer = Quantizer(qcfg)
    quantizer.configure(perchannel=True, grid=100, maxshrink=0.8)
    limits = FitLimits.for_dtype(torch.float32)

    counter = _AmaxCounter()
    with counter:
        grid = quantizer.fit_weight(x, limits)

    assert grid.scale.shape == (rows, 1)
    assert counter.amax_calls <= 4, (
        f"normalizer reduced the candidate axis in {counter.amax_calls} chunks"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_shrink_grid_default_cuda_peak_is_bounded():
    device = torch.device("cuda", torch.cuda.current_device())
    rows, columns = 8192, 128
    x = torch.randn(rows, columns, device=device, dtype=torch.float32)
    qcfg = QuantizeConfig(
        bits=4,
        group_size=128,
        sym=True,
        mse=MSEConfig(norm=2.0),
    )
    quantizer = Quantizer(qcfg)
    quantizer.configure(perchannel=True, grid=100, maxshrink=0.8)
    limits = FitLimits.for_module(torch.nn.Linear(1, 1, bias=False).to(device))

    quantizer.fit_weight(x, limits)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    quantizer.fit_weight(x, limits)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    # The previous 256 MiB default reached about 269 MiB for this shape.
    assert peak < 64 * MIB, f"shrink-grid peak {peak / MIB:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("bits", "sym", "group_size", "shape"),
    [
        (4, True, 128, (8192, 128)),
        (2, False, 128, (4096, 128)),
        (8, True, -1, (512, 512)),
        (4, False, 16, (1024, 16)),
    ],
)
def test_shrink_grid_default_matches_explicit_legacy_budget_bitwise(
    device, bits, sym, group_size, shape
):
    torch.manual_seed(11)
    x = torch.randn(*shape, dtype=torch.float32)
    if device == "cuda":
        x = x.to("cuda")
    # One row with exact candidate ties exercises the first-minimum order.
    x[::3] = 0.0

    def fit(grid_budget):
        qcfg = QuantizeConfig(
            bits=bits,
            group_size=group_size,
            sym=sym,
            mse=MSEConfig(norm=2.0, grid_budget=grid_budget),
        )
        quantizer = Quantizer(qcfg)
        quantizer.configure(perchannel=True, grid=100, maxshrink=0.8)
        limits = FitLimits.for_dtype(torch.float32)
        grid = quantizer.fit_weight(x, limits)
        return grid.scale, grid.zero, grid.code_lo, grid.code_hi

    default = fit(None)
    legacy = fit(256 << 20)
    bounded = fit(32 << 20)
    for actual, expected in ((default, legacy), (bounded, legacy)):
        for left, right in zip(actual, expected):
            if left is None or right is None:
                assert left is right
            else:
                assert _bitwise_equal(left, right)
