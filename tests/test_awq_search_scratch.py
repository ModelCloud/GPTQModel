# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ search scratch stays bounded and agrees with independent FP64 oracles."""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel_torch.awq_search import (
    activation_mean,
    replay_mse,
    weight_mean,
)


pytestmark = [pytest.mark.cpu, pytest.mark.gpu]


class _AllocationProbe(TorchDispatchMode):
    """Track the peak live bytes of storages allocated after the inputs."""

    def __init__(self, inputs=()):
        super().__init__()
        self._existing = {
            tensor.untyped_storage().data_ptr()
            for tensor in inputs
            if isinstance(tensor, torch.Tensor)
        }
        self._live = {}
        self.peak_bytes = 0

    def _live_bytes(self):
        total = 0
        dead = []
        for ptr, (ref, nbytes) in self._live.items():
            if ref() is None:
                dead.append(ptr)
            else:
                total += nbytes
        for ptr in dead:
            del self._live[ptr]
        return total

    def _record(self, value):
        if not isinstance(value, torch.Tensor):
            return
        storage = value.untyped_storage()
        ptr = storage.data_ptr()
        if ptr == 0 or ptr in self._existing or ptr in self._live:
            return
        self._live[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak_bytes = max(self.peak_bytes, self._live_bytes())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        values = out if isinstance(out, tuple) else (out,)
        for value in values:
            self._record(value)
        self.peak_bytes = max(self.peak_bytes, self._live_bytes())
        return out


def _oracle_replay_loss(reference, output, denominator_floor):
    total_elements = reference.numel()
    squared = (reference.double() - output.double()).square().sum()
    return squared / max(total_elements, denominator_floor)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_replay_mse_tiles_without_affecting_the_best_candidate(device, dtype):
    torch.manual_seed(1203)
    reference = torch.randn(2048, 4096, dtype=dtype, device=device)
    outputs = [
        (reference + torch.randn(reference.shape, dtype=dtype, device=device) * scale).to(dtype)
        for scale in (0.1, 0.05)
    ]

    with _AllocationProbe((reference, *outputs)) as probe:
        losses = [
            replay_mse([(reference, output)], device=device, denominator_floor=1)
            for output in outputs
        ]

    # The old full-chunk FP64 subtraction and square needed 32-64 MiB here.
    assert probe.peak_bytes <= 24 * 1024 * 1024
    expected = [_oracle_replay_loss(reference, output, 1) for output in outputs]
    tolerance = 1e-6 if dtype == torch.float16 else 1e-12
    for actual, oracle in zip(losses, expected):
        torch.testing.assert_close(actual, oracle, rtol=tolerance, atol=tolerance)

    # Selection quality is unchanged: the lower-loss candidate still wins.
    assert expected.index(min(expected)) == 1
    assert losses[1] < losses[0]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_replay_mse_tiles_noncontiguous_chunks(device):
    torch.manual_seed(2207)
    base = torch.randn(2048, 8192, dtype=torch.bfloat16, device=device)
    reference = base[:, ::2]
    output = (reference + 0.25).to(torch.bfloat16)
    assert not reference.is_contiguous()

    with _AllocationProbe((reference, output)) as probe:
        actual = replay_mse([(reference, output)], device=device, denominator_floor=1)

    expected = _oracle_replay_loss(reference, output, 1)
    assert probe.peak_bytes <= 24 * 1024 * 1024
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_activation_mean_matches_noncontiguous_chunk_oracle():
    base = torch.randn(8, 128, 64, dtype=torch.float16, device="cuda")
    x = base[:, ::2]
    assert not x.is_contiguous()
    flat = x.reshape(-1, x.shape[-1])
    expected = (flat.abs().sum(dim=0, dtype=torch.float32) / flat.shape[0]).to(x.dtype)

    actual = activation_mean(x, 1024)

    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_fp32_weight_mean_tiles_and_matches_fp64_oracle(device):
    torch.manual_seed(4096)
    weight = torch.randn(4096, 4096, dtype=torch.float32, device=device)
    group_size = 128
    expected_groups = weight.double().abs().reshape(4096, -1, group_size)
    expected = (
        expected_groups
        / (expected_groups.amax(dim=2, keepdim=True) + 1e-6)
    ).reshape_as(weight).mean(dim=0).float()

    with _AllocationProbe((weight,)) as probe:
        actual = weight_mean([weight], group_size)

    # Before tiling, FP32 copied the full 64 MiB matrix to take magnitudes.
    assert probe.peak_bytes <= 16 * 1024 * 1024
    assert actual.dtype == weight.dtype
    assert actual.device == weight.device
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "dtype,rows",
    [(torch.float16, 32768), (torch.float32, 16384)],
    ids=["fp16", "fp32"],
)
def test_cuda_activation_mean_avoids_a_full_chunk_magnitude_plane(dtype, rows):
    columns = 4096
    generator = torch.Generator(device="cuda").manual_seed(8561)
    x = torch.randn(rows, columns, dtype=dtype, device="cuda", generator=generator)
    chunk_rows = rows

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    actual = activation_mean(x, chunk_rows)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline

    # The old chunk-wide ``abs()`` plane is 128-256 MiB for these shapes.
    assert peak <= 128 * 1024 * 1024
    expected = (x.abs().sum(dim=0, dtype=torch.float32) / rows).to(dtype)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_activation_mean_fp64_fallback_stays_bounded_and_exact():
    rows, columns = 32768, 4096
    high = torch.finfo(torch.bfloat16).max
    x = torch.full((rows, columns), high, dtype=torch.bfloat16, device="cuda")
    x[1::2] = -high

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    actual = activation_mean(x, rows)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline

    expected = torch.full((columns,), high, dtype=torch.bfloat16, device="cuda")
    assert torch.equal(actual, expected)
    assert peak <= 192 * 1024 * 1024
