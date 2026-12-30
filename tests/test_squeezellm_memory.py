# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SqueezeLLM solver and Fisher-collection scratch bounds."""

from __future__ import annotations

import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.squeezellm import (
    fit_squeezellm_weight,
    select_squeezellm_outliers,
)
from gptqmodel.quantization.squeezellm_grad import collect_squeezellm_fishers


def _iter_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_tensors(item)


class FullSizeAllocationCounter(TorchDispatchMode):
    """Count freshly allocated tensors with exactly one numel and dtype."""

    def __init__(self, numel, dtype):
        super().__init__()
        self.numel = numel
        self.dtype = dtype
        self.total = 0
        self.max_live = 0
        self._live = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        for tensor in _iter_tensors(output):
            if (
                tensor.dtype == self.dtype
                and tensor.numel() == self.numel
                and tensor._base is None
                and tensor.untyped_storage().nbytes()
                == self.numel * tensor.element_size()
            ):
                if id(tensor) not in self._live:
                    self.total += 1
                    self._live[id(tensor)] = weakref.ref(tensor)
        for key, ref in list(self._live.items()):
            if ref() is None:
                del self._live[key]
        self.max_live = max(self.max_live, len(self._live))
        return output


class LiveBytes(TorchDispatchMode):
    """Track peak bytes of freshly allocated tensors inside the block."""

    def __init__(self):
        super().__init__()
        self._live = {}
        self.peak = 0

    def _drop_dead(self):
        for key, ref in list(self._live.items()):
            if ref() is None:
                del self._live[key]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        self._drop_dead()
        for tensor in _iter_tensors(output):
            if tensor._base is None and tensor.numel() > 0 and id(tensor) not in self._live:
                self._live[id(tensor)] = weakref.ref(tensor)
        self._drop_dead()
        storages = {}
        for ref in self._live.values():
            tensor = ref()
            if tensor is None:
                continue
            storage = tensor.untyped_storage()
            storages[(tensor.device, storage.data_ptr())] = storage.nbytes()
        live = sum(storages.values())
        self.peak = max(self.peak, live)
        return output


def test_live_bytes_counts_shared_storage_once():
    """Detached aliases must not be charged as separate allocations."""

    probe = LiveBytes()
    with probe:
        base = torch.empty(1024, dtype=torch.float32)
        alias_one = base.detach()
        alias_two = base.detach()
        clone = base.clone()

    nbytes = base.untyped_storage().nbytes()
    base_ptr = base.untyped_storage().data_ptr()
    assert alias_one.untyped_storage().data_ptr() == base_ptr
    assert alias_two.untyped_storage().data_ptr() == base_ptr
    assert clone.untyped_storage().data_ptr() != base_ptr
    assert probe.peak == 2 * nbytes, (
        f"LiveBytes counted {probe.peak} bytes for one shared storage plus a clone; "
        f"expected {2 * nbytes}"
    )


def test_fit_squeezellm_bounds_full_size_planes():
    """A BF16 fit must not materialize full-size FP32/BOOL scratch planes."""

    torch.manual_seed(0)
    weight = torch.randn(512, 64, dtype=torch.bfloat16)
    fisher = torch.rand(512, 64, dtype=torch.bfloat16) + 0.1
    numel = weight.numel()
    fp32 = FullSizeAllocationCounter(numel, torch.float32)
    bools = FullSizeAllocationCounter(numel, torch.bool)
    with fp32, bools:
        result = fit_squeezellm_weight(
            weight,
            fisher,
            bits=4,
            sensitivity_percent=2.0,
            outlier_percent=5.0,
            outlier_mode="percent",
            max_iters=2,
        )
    # Before the fix this shape allocated 24 full-size FP32 planes (peak 9)
    # and 27 full-size BOOL planes (peak 7).  The decoded output is the only
    # full-size FP32 plane the solver is allowed to keep resident.
    assert fp32.total <= 8, (
        f"fit materialized {fp32.total} full-size FP32 planes; "
        "expected bounded chunk scratch"
    )
    assert fp32.max_live <= 2, (
        f"fit held {fp32.max_live} full-size FP32 planes at once"
    )
    assert bools.max_live <= 3, (
        f"fit held {bools.max_live} full-size BOOL masks at once"
    )
    assert result.nnz > 0


@pytest.mark.parametrize("outlier_mode", ["percent", "iqr"])
def test_fit_squeezellm_bf16_matches_fp32_source(outlier_mode):
    """Narrow source selection must match the explicit FP32 solver path."""

    torch.manual_seed(3)
    weight = torch.randn(64, 33, dtype=torch.bfloat16)
    fisher = torch.rand(64, 33, dtype=torch.bfloat16) + 0.1
    weight[0, 0] = 25.0
    weight[-1, -1] = -30.0
    kwargs = {
        "bits": 4,
        "sensitivity_percent": 2.0,
        "outlier_mode": outlier_mode,
        "outlier_percent": 5.0,
        "outlier_iqr_range": 1.5,
        "max_iters": 4,
    }
    narrow = fit_squeezellm_weight(weight, fisher, **kwargs)
    wide = fit_squeezellm_weight(
        weight.to(torch.float32), fisher.to(torch.float32), **kwargs
    )
    for field in (
        "qweight",
        "codebook",
        "rows",
        "cols",
        "vals",
        "quantized_weight",
    ):
        assert torch.equal(
            getattr(narrow, field), getattr(wide, field)
        ), f"{field} differs between BF16 and FP32 source fits"


def test_chunked_outlier_selection_matches_full_tie_oracle():
    """Chunked top-k must keep full-selection tie order across a chunk edge."""

    from gptqmodel.utils.deterministic_order import deterministic_topk

    torch.manual_seed(4)
    weight = torch.randint(-3, 4, (1025, 1024)).to(torch.bfloat16)
    fisher = torch.randint(0, 5, (1025, 1024)).to(torch.bfloat16)
    mask, stats = select_squeezellm_outliers(
        weight,
        fisher,
        sensitivity_percent=0.1,
        outlier_mode="percent",
        outlier_percent=0.2,
        outlier_iqr_range=1.5,
    )
    numel = weight.numel()
    flat_weight = weight.float().reshape(-1)
    flat_fisher = fisher.float().reshape(-1)
    sensitivity_count = int(numel * 0.1 // 100)
    magnitude_count = int(numel * 0.2 // 100)
    _, sensitive_indices = deterministic_topk(
        flat_fisher.unsqueeze(0), sensitivity_count, prefer_direct=True
    )
    sensitive = torch.zeros(numel, dtype=torch.bool)
    sensitive[sensitive_indices.reshape(-1)] = True
    candidates = flat_weight.abs().masked_fill(sensitive, -float("inf"))
    _, magnitude_indices = deterministic_topk(
        candidates.unsqueeze(0), magnitude_count, prefer_direct=True
    )
    expected = sensitive.clone()
    expected[magnitude_indices.reshape(-1)] = True
    assert torch.equal(mask, expected.reshape_as(mask))
    assert stats["sensitivity_count"] == sensitivity_count
    assert stats["magnitude_count"] == magnitude_count


def test_outlier_selection_single_element_boundaries():
    weight = torch.tensor([[3.0]])
    fisher = torch.tensor([[0.0]])
    percent, percent_stats = select_squeezellm_outliers(
        weight,
        fisher,
        sensitivity_percent=0.0,
        outlier_mode="percent",
        outlier_percent=100.0,
        outlier_iqr_range=1.5,
    )
    assert bool(percent[0, 0])
    assert percent_stats["outlier_count"] == 1

    iqr, iqr_stats = select_squeezellm_outliers(
        weight,
        fisher,
        sensitivity_percent=0.0,
        outlier_mode="iqr",
        outlier_percent=0.0,
        outlier_iqr_range=1.5,
    )
    assert bool(iqr[0, 0])
    assert iqr_stats["outlier_count"] == 1

    zero_weight = torch.zeros((1, 1))
    zero_iqr, zero_stats = select_squeezellm_outliers(
        zero_weight,
        fisher,
        sensitivity_percent=0.0,
        outlier_mode="iqr",
        outlier_percent=0.0,
        outlier_iqr_range=1.5,
    )
    assert not bool(zero_iqr[0, 0])
    assert zero_stats["outlier_count"] == 0


class _ToyBlock(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.q = nn.Linear(hidden, hidden, bias=False)
        self.k = nn.Linear(hidden, hidden, bias=False)
        self.v = nn.Linear(hidden, hidden, bias=False)
        self.o = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        return self.o(self.q(x) + self.k(x) + self.v(x))


class _ToyLM(nn.Module):
    def __init__(self, layers, hidden, mode="normal"):
        super().__init__()
        self.emb = nn.Embedding(16, hidden)
        self.blocks = nn.ModuleList([_ToyBlock(hidden) for _ in range(layers)])
        self.head = nn.Linear(hidden, 16, bias=False)
        self.mode = mode
        self.to(torch.bfloat16)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, use_cache=False, **kwargs):
        del use_cache, kwargs
        x = self.emb(input_ids)
        for block in self.blocks:
            if self.mode == "double":
                y = block.q(x)
                x = block.o(y + block.q(x) + block.k(x) + block.v(x))
            else:
                x = block(x)
        return SimpleNamespace(logits=self.head(x).float())


def test_grad_capture_peak_is_bounded():
    """Per-call Fisher captures must be released during backward."""

    torch.manual_seed(0)
    model = _ToyLM(layers=4, hidden=256)
    projections = {}
    for index, block in enumerate(model.blocks):
        for name in ("q", "k", "v", "o"):
            projections[f"blocks.{index}.{name}"] = getattr(block, name)
    projections["head"] = model.head
    batch = {"input_ids": torch.randint(0, 16, (1, 2048))}
    probe = LiveBytes()
    with probe:
        fishers = collect_squeezellm_fishers(
            model, projections, [batch], device="cpu"
        )
    # Baseline holds every layer's detached input and output gradient until
    # after the full backward pass (~24.5 MiB).  Releasing single-call
    # captures as their output hooks fire keeps the peak under 20 MiB.
    assert probe.peak < 20 * 2**20, (
        f"Fisher collection peak {probe.peak / 2**20:.1f} MiB exceeded "
        "the bounded capture budget"
    )
    assert set(fishers) == set(projections)


@pytest.mark.parametrize("mode", ["double", "reentrant"])
def test_grad_multi_call_and_checkpoint_match_oracle(mode):
    from torch.utils.checkpoint import checkpoint

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(9, 4)
            self.proj = nn.Linear(4, 4, bias=False)
            self.head = nn.Linear(4, 9, bias=False)

        def get_input_embeddings(self):
            return self.emb

        def forward(self, input_ids, use_cache=False, **kwargs):
            del use_cache, kwargs
            hidden = self.emb(input_ids)
            if mode == "double":
                out = self.proj(hidden) + self.proj(hidden)
            else:
                out = checkpoint(self.proj, hidden, use_reentrant=True)
            return SimpleNamespace(logits=self.head(out))

    torch.manual_seed(7)
    model = Model()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.3)
    tokens = torch.tensor([1, 2, 3, 4, 5, 6])
    got = collect_squeezellm_fishers(
        model,
        {"proj": model.proj},
        [{"input_ids": tokens.unsqueeze(0)}],
        device="cpu",
    )["proj"]

    weight = model.proj.weight.detach().clone().requires_grad_(True)
    hidden = model.emb(tokens)
    if mode == "double":
        projected = torch.nn.functional.linear(hidden, weight)
        projected = projected + torch.nn.functional.linear(hidden, weight)
    else:
        projected = torch.nn.functional.linear(hidden, weight)
    logits = torch.nn.functional.linear(projected, model.head.weight.detach())
    loss = torch.nn.functional.cross_entropy(
        logits[:-1], tokens[1:], reduction="mean"
    )
    (gradient,) = torch.autograd.grad(loss, weight)
    expected = gradient.square()
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)
