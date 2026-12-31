# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak-scratch regressions for FEED chunks and producer amax calibration."""

from __future__ import annotations

import weakref

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.activation_calibration import BoundaryMaximum
from gptqmodel.quantization.feed import FeedStats, iter_feed_chunks
from gptqmodel.utils.deterministic_order import deterministic_topk
from gptqmodel_torch.nn import rms_norm_with_float32_gain


MIB = 1024 * 1024
WORK_TILE_ELEMENTS = 2 << 20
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


def _peak_bytes(device: torch.device, inputs, fn):
    if device.type == "cuda":
        for _ in range(2):
            fn()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        result = fn()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        del result
        return peak
    with _LiveBytesProbe(inputs) as probe:
        result = fn()
    del result
    return probe.peak


class _LinearRouter(nn.Module):
    def __init__(self, weight: torch.Tensor, top_k: int):
        super().__init__()
        self.weight = weight
        self.top_k = top_k

    def forward(self, hidden):
        return F.linear(hidden, self.weight)


@pytest.mark.parametrize("device", DEVICES)
def test_feed_chunk_tiles_rows_and_matches_full_chunk_oracle(device):
    experts, hidden, chunk_rows, top_k = 25, 4096, 600, 2
    torch.manual_seed(1201)
    weight = torch.randn(
        (experts, hidden), dtype=torch.float16, device=device
    ) * 0.05
    # Duplicate rows across the tile boundary create skipped zero pairs in
    # both the first and the last tile.
    weight[3] = weight[0]
    weight[23] = weight[0]
    gain = torch.ones(hidden, dtype=torch.float32, device=device)
    router = _LinearRouter(weight, top_k)
    calls = []

    def norm(hidden_states):
        calls.append(hidden_states.shape[0])
        return rms_norm_with_float32_gain(hidden_states, weight=gain, eps=1e-6)

    stats = FeedStats()
    chunks = list(
        iter_feed_chunks(router, norm, torch.float16, chunk_rows, stats=stats)
    )
    assert len(chunks) == 1
    tile_rows = WORK_TILE_ELEMENTS // hidden
    assert max(calls) <= tile_rows
    assert len(calls) > 1, "the fixture must exercise more than one row tile"

    pairs = [(i, j) for i in range(experts) for j in range(experts) if i != j]
    pair_i = torch.tensor([i for i, _ in pairs], dtype=torch.long, device=device)
    pair_j = torch.tensor([j for _, j in pairs], dtype=torch.long, device=device)
    differences = weight[pair_i].to(dtype=torch.float32)
    differences.sub_(weight[pair_j].to(dtype=torch.float32))
    nonzero = differences.ne(0).any(dim=1)
    expected_skipped = int((~nonzero).sum().item())
    differences = differences[nonzero]
    pair_i = pair_i[nonzero]
    targets = pair_i.to(dtype=torch.long)
    normalized = rms_norm_with_float32_gain(differences, weight=gain, eps=1e-6)
    vectors = normalized.to(dtype=torch.float32).to(device=device, dtype=torch.float16)
    logits = F.linear(vectors, weight)
    _, selected = deterministic_topk(logits, top_k, dim=-1)
    selected = selected.to(dtype=torch.long)
    hit = (selected == targets.unsqueeze(1)).any(dim=1)

    chunk = chunks[0]
    assert torch.equal(chunk.targets, targets)
    assert torch.equal(chunk.vectors, vectors)
    assert torch.equal(chunk.selected, selected)
    assert torch.equal(chunk.hit, hit)
    assert stats.zero_difference_count == expected_skipped
    assert stats.candidate_count == targets.numel()
    assert stats.chunk_count == 1
    assert stats.hit_count == int(hit.sum().item())


@pytest.mark.parametrize("device", DEVICES)
def test_feed_chunk_tile_tie_order_stays_deterministic(device):
    experts, hidden, chunk_rows, top_k = 25, 4096, 600, 2
    torch.manual_seed(1202)
    weight = torch.randn(
        (experts, hidden), dtype=torch.bfloat16, device=device
    ) * 0.05
    weight[5] = weight[0]
    gain = torch.ones(hidden, dtype=torch.float32, device=device)

    class _TiedRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = weight
            self.top_k = top_k

        def forward(self, hidden_states):
            return torch.zeros(
                (hidden_states.shape[0], experts),
                dtype=torch.bfloat16,
                device=hidden_states.device,
            )

    def norm(hidden_states):
        return rms_norm_with_float32_gain(hidden_states, weight=gain, eps=1e-6)

    stats = FeedStats()
    chunks = list(
        iter_feed_chunks(
            _TiedRouter(), norm, torch.bfloat16, chunk_rows, stats=stats
        )
    )
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.targets.numel() == chunk.vectors.shape[0]
    expected_selected = torch.tensor(
        [[0, 1]] * chunk.targets.numel(), dtype=torch.long, device=device
    )
    assert torch.equal(chunk.selected, expected_selected)
    assert stats.zero_difference_count == 2
    assert stats.chunk_count == 1


@pytest.mark.parametrize("device", DEVICES)
def test_feed_chunk_peak_bounds_full_planes(device):
    experts, hidden, chunk_rows = 48, 4096, 2048
    torch.manual_seed(1203)
    weight = torch.randn(
        (experts, hidden), dtype=torch.bfloat16, device=device
    ) * 0.02
    gain = torch.ones(hidden, dtype=torch.float32, device=device)

    class _ZeroRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = weight
            self.top_k = 1

        def forward(self, hidden_states):
            return torch.zeros(
                (hidden_states.shape[0], experts),
                dtype=torch.bfloat16,
                device=hidden_states.device,
            )

    def norm(hidden_states):
        return rms_norm_with_float32_gain(hidden_states, weight=gain, eps=1e-6)

    def run():
        return next(
            iter_feed_chunks(
                _ZeroRouter(), norm, torch.bfloat16, chunk_rows=chunk_rows
            )
        )

    peak = _peak_bytes(torch.device(device), (weight, gain), run)
    assert peak < 64 * MIB, (
        f"FEED chunk peaked at {peak / MIB:.2f} MiB, expected below 64 MiB"
    )


@pytest.mark.parametrize("device", DEVICES)
def test_boundary_maximum_amax_bounds_abs_plane(device):
    rows, width = 2048, 4096
    torch.manual_seed(1204)
    value = torch.randn(
        (rows, width), dtype=torch.bfloat16, device=device
    )

    def run():
        maximum = BoundaryMaximum()
        maximum.observe(value)
        return maximum

    peak = _peak_bytes(torch.device(device), (value,), run)
    assert peak < 2 * MIB, (
        f"BoundaryMaximum observation peaked at {peak / MIB:.2f} MiB, "
        "expected below 2 MiB"
    )
    maximum = run()
    assert maximum.amax == float(value.abs().amax())
    assert maximum.tokens == rows
    assert maximum.calls == 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_boundary_maximum_matches_abs_amax_values(device, dtype):
    torch.manual_seed(1205)
    value = torch.randn((33, 128), dtype=dtype, device=device)
    value[0, 0] = -0.0
    value[1, 17] = 1e-30
    maximum = BoundaryMaximum()
    maximum.observe(value)
    assert maximum.amax == float(value.abs().amax())

    noncontiguous = value.t().contiguous().t()
    assert not noncontiguous.is_contiguous()
    other = BoundaryMaximum()
    other.observe(noncontiguous)
    assert other.amax == float(noncontiguous.abs().amax())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_boundary_maximum_propagates_nonfinite_values(device, bad_value):
    value = torch.ones((8, 128), dtype=torch.bfloat16, device=device)
    value[3, 17] = bad_value
    maximum = BoundaryMaximum()
    maximum.observe(value)
    maximum.observe(torch.ones((8, 128), dtype=torch.bfloat16, device=device))
    with pytest.raises(ValueError, match="finite"):
        _ = maximum.amax
