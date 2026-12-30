# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""FEED synthetic-calibration core: independent arithmetic and routing checks."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.quantization.feed import (
    FeedStats,
    compute_expert_intermediate,
    extract_router_logits,
    iter_feed_chunks,
    router_logits,
    router_top_k,
    router_weight,
)


class _LinearRouter(nn.Module):
    def __init__(self, weight, top_k: int):
        super().__init__()
        self.weight = nn.Parameter(weight.clone())
        self.top_k = top_k

    def forward(self, hidden):
        logits = F.linear(hidden, self.weight)
        return logits, torch.softmax(logits.float(), dim=-1)


class _DictRouter(nn.Module):
    def __init__(self, weight, top_k: int):
        super().__init__()
        self.weight = nn.Parameter(weight.clone())
        self.top_k = top_k

    def forward(self, hidden):
        return {"router_logits": F.linear(hidden, self.weight)}


class _TensorRouter(nn.Module):
    def __init__(self, weight, top_k: int):
        super().__init__()
        self.weight = nn.Parameter(weight.clone())
        self.top_k = top_k

    def forward(self, hidden):
        return F.linear(hidden, self.weight)


class _RMSNorm(nn.Module):
    def __init__(self, gain, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.as_tensor(gain, dtype=torch.float32).clone())
        self.eps = float(eps)

    def forward(self, hidden):
        values = hidden.float()
        return values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight


def _stable_topk(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Independent tie rule: stable sort, lower expert index first."""

    return torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :k]


def _fp64_feed_vector(weight_i, weight_j, gain, eps):
    diff = weight_i.double() - weight_j.double()
    return diff / torch.sqrt(diff.square().mean() + eps) * gain.double()


@pytest.mark.cpu
def test_feed_order_and_fp64_vector_oracle():
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    gain = torch.tensor([1.0, 2.0])
    router = _LinearRouter(weight, top_k=1)
    norm = _RMSNorm(gain, eps=1e-5)
    stats = FeedStats()
    chunks = list(iter_feed_chunks(router, norm, torch.float32, chunk_rows=2, stats=stats))

    pairs = [(i, j) for i in range(3) for j in range(3) if i != j]
    targets = torch.cat([chunk.targets for chunk in chunks])
    vectors = torch.cat([chunk.vectors for chunk in chunks])
    assert targets.tolist() == [i for i, _ in pairs]
    assert stats.zero_difference_count == 0
    assert stats.candidate_count == 6
    assert stats.chunk_count == 3

    for row, (i, j) in enumerate(pairs):
        expected = _fp64_feed_vector(weight[i], weight[j], gain, 1e-5)
        torch.testing.assert_close(vectors[row].double(), expected, atol=1e-6, rtol=1e-6)

    all_logits = F.linear(vectors, weight)
    expected_selected = _stable_topk(all_logits, 1)
    selected = torch.cat([chunk.selected for chunk in chunks])
    hit = torch.cat([chunk.hit for chunk in chunks])
    assert torch.equal(selected, expected_selected)
    assert torch.equal(hit, (expected_selected == targets[:, None]).any(dim=1))


@pytest.mark.cpu
def test_feed_skips_zero_differences_and_counts_them():
    weight = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    router = _LinearRouter(weight, top_k=1)
    norm = _RMSNorm(torch.ones(2), eps=1e-6)
    stats = FeedStats()
    chunks = list(iter_feed_chunks(router, norm, torch.float32, chunk_rows=8, stats=stats))

    assert stats.zero_difference_count == 2
    assert stats.candidate_count == 4
    assert stats.chunk_count == 1
    targets = torch.cat([chunk.targets for chunk in chunks])
    vectors = torch.cat([chunk.vectors for chunk in chunks])
    assert targets.tolist() == [0, 1, 2, 2]
    assert (vectors.abs().sum(dim=1) > 0).all()


@pytest.mark.cpu
def test_feed_router_tie_is_deterministic_and_reports_misses():
    weight = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    router = _LinearRouter(weight, top_k=1)
    norm = _RMSNorm(torch.ones(2), eps=1e-6)

    first = list(iter_feed_chunks(router, norm, torch.float32, chunk_rows=4))
    second = list(iter_feed_chunks(router, norm, torch.float32, chunk_rows=4))
    selected = torch.cat([chunk.selected for chunk in first])
    targets = torch.cat([chunk.targets for chunk in first])
    hit = torch.cat([chunk.hit for chunk in first])

    # Pair (0, 2) has a tie between experts 0 and 1; the lower index wins.
    assert targets.tolist() == [0, 1, 2, 2]
    assert selected.flatten().tolist() == [0, 0, 2, 2]
    assert hit.tolist() == [True, False, True, True]
    assert torch.equal(
        selected,
        torch.cat([chunk.selected for chunk in second]),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FEED routing parity")
def test_feed_router_boundary_ties_match_cpu():
    # Three identical experts compete for two slots across chunk boundaries.
    weight = torch.tensor([[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 3)

    def route(device):
        router = _LinearRouter(weight.to(device), top_k=2)
        norm = _RMSNorm(torch.ones(2, device=device), eps=1e-6)
        chunks = list(iter_feed_chunks(router, norm, torch.float32, chunk_rows=5))
        return torch.cat([chunk.selected for chunk in chunks]).cpu()

    expected = torch.tensor([[0, 1]] * 9 + [[3, 4]] * 9)
    assert torch.equal(route("cpu"), expected)
    assert torch.equal(route("cuda"), expected)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_feed_fp64_router_weights_keep_tie_order(device):
    weight = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float64, device=device)
    router = _LinearRouter(weight, top_k=1)
    norm = _RMSNorm(torch.ones(2), eps=1e-6).to(device)

    chunks = list(iter_feed_chunks(router, norm, torch.float64, chunk_rows=8))
    targets = torch.cat([chunk.targets for chunk in chunks])
    selected = torch.cat([chunk.selected for chunk in chunks])
    hit = torch.cat([chunk.hit for chunk in chunks])

    assert targets.tolist() == [0, 1, 2, 2]
    assert selected.flatten().tolist() == [0, 0, 2, 2]
    assert hit.tolist() == [True, False, True, True]


@pytest.mark.cpu
def test_feed_top_k_two_matches_stable_sort_oracle():
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.8, 0.1], [0.1, 0.8]])
    router = _LinearRouter(weight, top_k=2)
    norm = _RMSNorm(torch.ones(2), eps=1e-6)
    stats = FeedStats()
    chunks = list(iter_feed_chunks(router, norm, torch.float32, chunk_rows=5, stats=stats))
    targets = torch.cat([chunk.targets for chunk in chunks])
    vectors = torch.cat([chunk.vectors for chunk in chunks])
    selected = torch.cat([chunk.selected for chunk in chunks])
    hit = torch.cat([chunk.hit for chunk in chunks])

    expected = _stable_topk(F.linear(vectors, weight), 2)
    assert selected.shape == (12, 2)
    assert torch.equal(selected, expected)
    assert torch.equal(hit, (expected == targets[:, None]).any(dim=1))
    assert (~hit).any()
    assert stats.hit_count == int(hit.sum().item())


@pytest.mark.cpu
def test_feed_activation_dtype_and_router_output_forms():
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float16)
    gain = torch.tensor([1.0, 2.0], dtype=torch.float32)
    norm = _RMSNorm(gain, eps=1e-5)

    for router_cls in (_LinearRouter, _DictRouter, _TensorRouter):
        router = router_cls(weight, top_k=1)
        chunks = list(iter_feed_chunks(router, norm, torch.float16, chunk_rows=2))
        assert chunks
        for chunk in chunks:
            assert chunk.vectors.dtype == torch.float16
            assert chunk.selected.dtype == torch.long
        vectors = torch.cat([chunk.vectors for chunk in chunks])
        expected = _fp64_feed_vector(
            torch.tensor([1.0, 0.0]),
            torch.tensor([0.0, 1.0]),
            gain,
            1e-5,
        ).half()
        torch.testing.assert_close(vectors[0], expected, atol=1e-3, rtol=1e-3)

    assert torch.is_tensor(extract_router_logits([torch.zeros(2, 3), torch.ones(2, 3)]))
    assert extract_router_logits({"logits": torch.zeros(2, 3)}).shape == (2, 3)
    assert extract_router_logits(torch.zeros(2, 3)).shape == (2, 3)


@pytest.mark.cpu
def test_feed_rejects_nonfinite_and_invalid_inputs():
    router = _LinearRouter(torch.tensor([[float("nan"), 0.0], [0.0, 1.0]]), top_k=1)
    norm = _RMSNorm(torch.ones(2), eps=1e-6)
    with pytest.raises(ValueError, match="non-finite"):
        next(iter_feed_chunks(router, norm, torch.float32, chunk_rows=2))

    finite_router = _LinearRouter(
        torch.tensor([[3e38, 0.0], [-3e38, 0.0]], dtype=torch.float32),
        top_k=1,
    )
    with pytest.raises(ValueError, match="non-finite"):
        next(iter_feed_chunks(finite_router, norm, torch.float32, chunk_rows=2))

    valid_router = _LinearRouter(torch.tensor([[1.0, 0.5], [0.0, 1.0]]), top_k=1)

    class _NanNorm(nn.Module):
        def forward(self, hidden):
            return torch.full_like(hidden, float("nan"))

    with pytest.raises(ValueError, match="norm produced non-finite"):
        next(iter_feed_chunks(valid_router, _NanNorm(), torch.float32, chunk_rows=2))

    class _OverflowNorm(nn.Module):
        def forward(self, hidden):
            return torch.full_like(hidden, 1e10)

    with pytest.raises(ValueError, match="overflow"):
        next(iter_feed_chunks(valid_router, _OverflowNorm(), torch.float16, chunk_rows=2))

    with pytest.raises(ValueError, match="chunk_rows"):
        next(iter_feed_chunks(valid_router, norm, torch.float32, 0))
    with pytest.raises(ValueError, match="activation_dtype"):
        next(iter_feed_chunks(valid_router, norm, torch.int64, 2))
    with pytest.raises(ValueError):
        router_top_k(_LinearRouter(torch.tensor([[1.0, 0.5], [0.0, 0.0]]), top_k=3))
    bad_weight_router = nn.Module()
    bad_weight_router.weight = torch.zeros(2, 2, 2)
    with pytest.raises(ValueError, match=r"shape \[experts, hidden\]"):
        router_weight(bad_weight_router)


@pytest.mark.cpu
def test_feed_router_logits_validates_output_shape():
    router = _DictRouter(torch.tensor([[1.0, 0.5], [0.0, 0.0]]), top_k=1)
    logits = router_logits(router, torch.randn(3, 2), num_experts=2)
    assert logits.shape == (3, 2)
    with pytest.raises(ValueError, match="expected 3"):
        router_logits(router, torch.randn(3, 2), num_experts=3)


class _SiluExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.act_fn = nn.SiLU()


class _InterleavedGateExperts(nn.Module):
    is_concatenated = False

    def _apply_gate(self, fused):
        return F.silu(fused[..., ::2]) * fused[..., 1::2]


@pytest.mark.cpu
def test_feed_intermediate_uses_actual_expert_activation():
    torch.manual_seed(0)
    gate = nn.Linear(4, 3, bias=False)
    up = nn.Linear(4, 3, bias=False)
    rows = torch.randn(5, 4)

    expected = F.silu(gate(rows)) * up(rows)
    actual_silu = compute_expert_intermediate(_SiluExperts(), gate, up, rows)
    actual_interleaved = compute_expert_intermediate(_InterleavedGateExperts(), gate, up, rows)
    torch.testing.assert_close(actual_silu, expected)
    torch.testing.assert_close(actual_interleaved, expected)
    assert actual_silu.dtype == rows.dtype
    assert actual_silu.device == rows.device
    assert actual_silu.shape != rows.shape

    class _NoActivation(nn.Module):
        pass

    with pytest.raises(ValueError, match="neither `_apply_gate` nor `act_fn`"):
        compute_expert_intermediate(_NoActivation(), gate, up, rows)
