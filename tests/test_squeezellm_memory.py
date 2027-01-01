# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SqueezeLLM solver and Fisher-collection scratch bounds."""

from __future__ import annotations

import threading
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.squeezellm_processor import SqueezeLLMProcessor
from gptqmodel.quantization.squeezellm import (
    fit_squeezellm_weight,
    select_squeezellm_outliers,
)
from gptqmodel.quantization.squeezellm_grad import (
    SqueezeLLMFisherStore,
    SqueezeLLMGradientError,
    collect_squeezellm_fishers,
)


MIB = 1 << 20
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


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


class _IgnoringLiveBytes(LiveBytes):
    """LiveBytes probe that excludes already-existing input storages."""

    def __init__(self, ignore=()):
        super().__init__()
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        self._drop_dead()
        for tensor in _iter_tensors(output):
            if (
                tensor._base is None
                and tensor.numel() > 0
                and id(tensor) not in self._live
                and tensor.untyped_storage().data_ptr() not in self._ignore
            ):
                self._live[id(tensor)] = weakref.ref(tensor)
        self._drop_dead()
        storages = {}
        for ref in self._live.values():
            tensor = ref()
            if tensor is None:
                continue
            storage = tensor.untyped_storage()
            if storage.data_ptr() in self._ignore:
                continue
            storages[(tensor.device, storage.data_ptr())] = storage.nbytes()
        self.peak = max(self.peak, sum(storages.values()))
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


class _ManyProjectionLM(nn.Module):
    def __init__(self, width=128, count=12, vocab=8):
        super().__init__()
        self.emb = nn.Embedding(vocab, width)
        self.projections = nn.ModuleList(
            [nn.Linear(width, width, bias=False) for _ in range(count)]
        )
        self.head = nn.Linear(width, vocab, bias=False)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, use_cache=False, **kwargs):
        del use_cache, kwargs
        hidden = self.emb(input_ids)
        for projection in self.projections:
            hidden = projection(hidden)
        return SimpleNamespace(logits=self.head(hidden))


def test_fisher_accumulator_groups_bound_live_storage_and_match_single_collection(tmp_path):
    """Grouped replay must cap resident FP32 accumulators without changing results."""

    torch.manual_seed(11)
    model = _ManyProjectionLM(width=128, count=12)
    projections = {
        f"p{index}": projection
        for index, projection in enumerate(model.projections)
    }
    batch = {"input_ids": torch.tensor([[1, 2, 3, 4]])}
    projection_bytes = 128 * 128 * torch.tensor([], dtype=torch.float32).element_size()
    budget = 2 * projection_bytes
    total_accumulator_bytes = len(projections) * projection_bytes

    probe = LiveBytes()
    with probe:
        bounded = collect_squeezellm_fishers(
            model,
            projections,
            [batch],
            device="cpu",
            accumulator_budget_bytes=budget,
            storage_dir=tmp_path,
        )
    unbounded_probe = LiveBytes()
    with unbounded_probe:
        unbounded = collect_squeezellm_fishers(
            model,
            projections,
            [batch],
            device="cpu",
            accumulator_budget_bytes=total_accumulator_bytes,
        )

    assert probe.peak < unbounded_probe.peak, (
        f"bounded peak {probe.peak} did not improve on unbounded peak "
        f"{unbounded_probe.peak} for {total_accumulator_bytes} accumulator bytes"
    )
    assert set(unbounded) == set(projections)
    for name in projections:
        torch.testing.assert_close(
            bounded[name], unbounded[name], rtol=0.0, atol=0.0
        )
    unbounded.clear()
    assert set(bounded) == set(projections)
    for name, projection in projections.items():
        single = collect_squeezellm_fishers(
            model,
            {name: projection},
            [batch],
            device="cpu",
            accumulator_budget_bytes=budget,
            storage_dir=tmp_path,
        )
        torch.testing.assert_close(
            bounded[name], single[name], rtol=0.0, atol=0.0
        )
        single.clear()

    bounded.clear()
    assert list(tmp_path.iterdir()) == []


def test_bounded_fisher_replay_matches_repeats_routing_exclusions_and_padding(tmp_path):
    class RoutedRepeatLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(8, 4)
            self.proj_a = nn.Linear(4, 4, bias=False)
            self.proj_b = nn.Linear(4, 4, bias=False)
            self.head = nn.Linear(4, 8, bias=False)

        def get_input_embeddings(self):
            return self.emb

        def forward(self, input_ids, use_cache=False, **kwargs):
            del use_cache, kwargs
            hidden = self.emb(input_ids)
            repeated = self.proj_a(hidden) + self.proj_a(hidden)
            if int(input_ids[0, 0]) != 2:
                repeated = self.proj_b(repeated)
            return SimpleNamespace(logits=self.head(repeated))

    torch.manual_seed(13)
    model = RoutedRepeatLM()
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 0], [2, 4, 5, 1]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
    }
    projections = {
        "proj_a": model.proj_a,
        "proj_b": model.proj_b,
        "head": model.head,
    }
    budget = 8 * 4 * 4
    bounded = collect_squeezellm_fishers(
        model,
        projections,
        [batch],
        device="cpu",
        exclude_token_ids=(2,),
        accumulator_budget_bytes=budget,
        storage_dir=tmp_path,
    )
    for name, projection in projections.items():
        expected = collect_squeezellm_fishers(
            model,
            {name: projection},
            [batch],
            device="cpu",
            exclude_token_ids=(2,),
            accumulator_budget_bytes=budget,
            storage_dir=tmp_path,
        )
        assert torch.equal(bounded[name], expected[name]), name
        expected.clear()
    bounded.clear()
    assert list(tmp_path.iterdir()) == []


def test_bounded_fisher_failure_restores_state_and_removes_storage(tmp_path, monkeypatch):
    model = _ManyProjectionLM(width=16, count=3)
    model.train()
    model.projections[0].eval()
    model.head.weight.requires_grad_(False)
    training_before = [(module, module.training) for module in model.modules()]
    requires_grad_before = [param.requires_grad for param in model.parameters()]
    forward = model.forward
    calls = 0

    def fail_after_first_group(*args, **kwargs):
        nonlocal calls
        calls += 1
        output = forward(*args, **kwargs)
        if calls == 2:
            assert len(list(tmp_path.glob("*/*.safetensors"))) == 1
            output.logits = torch.full_like(output.logits, float("nan"))
        return output

    monkeypatch.setattr(model, "forward", fail_after_first_group)

    projections = {
        f"p{index}": projection
        for index, projection in enumerate(model.projections)
    }
    budget = 16 * 16 * 4
    with pytest.raises(SqueezeLLMGradientError, match="non-finite"):
        collect_squeezellm_fishers(
            model,
            projections,
            [{"input_ids": torch.tensor([[1, 2, 3, 4]])}],
            device="cpu",
            accumulator_budget_bytes=budget,
            storage_dir=tmp_path,
        )

    assert list(tmp_path.iterdir()) == []
    assert all(
        module.training == was_training
        for module, was_training in training_before
    )
    assert [
        param.requires_grad for param in model.parameters()
    ] == requires_grad_before
    assert all(param.grad is None for param in model.parameters())
    assert not model.emb._forward_hooks
    assert all(not projection._forward_hooks for projection in model.projections)


def test_fisher_budget_must_cover_largest_projection(tmp_path):
    model = _ManyProjectionLM(width=16, count=3)
    projections = {
        f"p{index}": projection
        for index, projection in enumerate(model.projections)
    }
    with pytest.raises(SqueezeLLMGradientError, match="budget"):
        collect_squeezellm_fishers(
            model,
            projections,
            [{"input_ids": torch.tensor([[1, 2, 3, 4]])}],
            device="cpu",
            accumulator_budget_bytes=16,
            storage_dir=tmp_path,
        )
    assert list(tmp_path.iterdir()) == []


def test_processor_failed_run_clears_fisher_store(tmp_path):
    from gptqmodel import CalibrationConfig
    from gptqmodel.looper.squeezellm_processor import SqueezeLLMProcessor
    from gptqmodel.quantization.config import SqueezeLLMConfig

    store = SqueezeLLMFisherStore.create(tmp_path)
    store.put("proj", torch.zeros((2, 2), dtype=torch.float32))
    processor = SqueezeLLMProcessor(
        tokenizer=None,
        qcfg=SqueezeLLMConfig(offload=OffloadConfig(enabled=False)),
        calibration=CalibrationConfig(),
        squeezellm_fishers=store,
    )
    processor.release_failed_run()
    assert len(store) == 0
    assert list(tmp_path.iterdir()) == []


def test_processor_hydrates_fisher_when_its_solver_runs(tmp_path):
    from gptqmodel import CalibrationConfig
    from gptqmodel.looper.named_module import NamedModule
    from gptqmodel.looper.squeezellm_processor import SqueezeLLMProcessor
    from gptqmodel.quantization.config import SqueezeLLMConfig

    store = SqueezeLLMFisherStore.create(tmp_path)
    modules = [NamedModule(nn.Linear(8, 8), name, name, 0) for name in ("q_proj", "k_proj")]
    for module in modules:
        store.put(module.full_name, torch.ones((8, 8), dtype=torch.float32))
    processor = SqueezeLLMProcessor(
        tokenizer=None,
        qcfg=SqueezeLLMConfig(offload=OffloadConfig(enabled=False), max_iters=2),
        calibration=CalibrationConfig(),
        squeezellm_fishers=store,
    )
    try:
        for module in modules:
            processor.preprocess(module)
        assert list(store) == ["q_proj", "k_proj"]
        assert len(list(tmp_path.glob("*/*.safetensors"))) == 2

        processor.process(modules[0])
        assert "squeezellm_result" in modules[0].state
        assert list(store) == ["k_proj"]
        assert len(list(tmp_path.glob("*/*.safetensors"))) == 1
    finally:
        processor.release_failed_run()
    assert list(tmp_path.iterdir()) == []


def test_fisher_store_replaces_values_and_can_reopen_after_clear(tmp_path):
    store = SqueezeLLMFisherStore.create(tmp_path)
    expected = torch.ones((2, 2))
    try:
        store.put("proj", expected)
        with pytest.raises(SqueezeLLMGradientError, match="2-D tensor"):
            store["proj"] = expected.flatten()
        assert torch.equal(store["proj"], expected)

        store["proj"] = expected + 1
        assert torch.equal(store["proj"], expected + 1)
        store.clear()
        assert list(tmp_path.iterdir()) == []

        store["proj"] = expected
        assert torch.equal(store["proj"], expected)
    finally:
        store.clear()
    assert list(tmp_path.iterdir()) == []


def test_fisher_store_releases_mapped_view_before_windows_unlink(tmp_path, monkeypatch):
    from gptqmodel.quantization import squeezellm_grad

    load_file = squeezellm_grad.safetensors_load_file
    mapped_views = []

    def record_loaded_view(*args, **kwargs):
        payload = load_file(*args, **kwargs)
        mapped_views.append(weakref.ref(payload["fisher"]))
        return payload

    monkeypatch.setattr(squeezellm_grad, "_WINDOWS", True, raising=False)
    monkeypatch.setattr(squeezellm_grad, "safetensors_load_file", record_loaded_view)
    store = SqueezeLLMFisherStore.create(tmp_path)
    expected = torch.ones((512, 512))
    try:
        store.put("proj", expected)
        consumed = store.pop("proj")
        assert torch.equal(consumed, expected)
        assert len(mapped_views) == 1 and mapped_views[0]() is None
        assert not list(tmp_path.glob("*/*.safetensors"))
    finally:
        store.clear()


def _squeezellm_processor_fixture(
    device, dtype, rows=2048, cols=2048, *, conv1d=False, fisher_dtype=None
):
    torch.manual_seed(19)
    if conv1d:
        from gptqmodel_torch.conv1d import Conv1D

        wrapped = Conv1D(nf=rows, nx=cols).to(device=device, dtype=dtype)
        weight = torch.randn(cols, rows, dtype=dtype, device=device)
        replay_shape = (rows, cols)
    else:
        wrapped = nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
        weight = torch.randn(rows, cols, dtype=dtype, device=device)
        replay_shape = (rows, cols)
    wrapped.weight.data.copy_(weight)
    decoded = torch.randn(replay_shape, dtype=torch.float32, device=device)
    named = NamedModule(
        wrapped, "proj", "model.layers.0.self_attn.q_proj", layer_index=0
    )
    named.state.setdefault("in_features", cols)
    named.state.setdefault("out_features", rows)
    fisher = torch.ones(
        (rows, cols),
        dtype=fisher_dtype or torch.float32,
        device=device,
    )
    result = SimpleNamespace(
        qweight=torch.zeros((cols // 32, rows), dtype=torch.int32, device=device),
        codebook=torch.zeros((rows, 8), dtype=torch.float32, device=device),
        rows=torch.zeros((rows + 1,), dtype=torch.int32, device=device),
        cols=torch.zeros((0,), dtype=torch.int32, device=device),
        vals=torch.zeros((0,), dtype=torch.float32, device=device),
        quantized_weight=decoded,
        in_features=cols,
        out_features=rows,
        bits=3,
        nnz=0,
        stats={},
    )

    class _Task:
        nsamples = 1

        def __init__(self, *, module, qcfg, fisher):
            self.fisher = fisher

        def quantize(self):
            return result, 0.0, 0.0

        def free(self):
            self.fisher = None

    processor = object.__new__(SqueezeLLMProcessor)
    processor.calculate_w_wq_diff = True
    processor.squeezellm_fishers = {"model.layers.0.self_attn.q_proj": fisher}
    processor.task_cls = _Task
    processor.lock = threading.RLock()
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    named.state["squeezellm_cfg"] = SimpleNamespace()
    return processor, named, weight, decoded


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("conv1d", [False, True])
def test_squeezellm_processor_diff_matches_fp32_reference(device, dtype, conv1d):
    processor, named, weight, decoded = _squeezellm_processor_fixture(
        device, dtype, rows=37, cols=29, conv1d=conv1d
    )
    expected_replay = (
        decoded.t() if conv1d else decoded
    ).to(dtype=dtype).clone()
    expected_diff = weight.to(dtype=torch.float32) - expected_replay.to(
        dtype=torch.float32
    )
    SqueezeLLMProcessor.process(processor, named)
    assert named.state["w_wq_diff"].dtype == torch.float32
    assert torch.equal(named.state["w_wq_diff"], expected_diff)
    assert torch.equal(named.weight.data, expected_replay)
    assert named.state["wq"].device.type == "cpu"
    assert torch.equal(named.state["wq"], expected_replay.cpu())
    named.weight.data.fill_(0)
    assert torch.equal(named.state["wq"], expected_replay.cpu())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "rows,cols,conv1d", [(0, 7, False), (1, 1, False), (3, 5, True), (17, 129, True)]
)
def test_squeezellm_processor_diff_boundary_shapes(device, rows, cols, conv1d):
    processor, named, weight, decoded = _squeezellm_processor_fixture(
        device, torch.float16, rows=rows, cols=cols, conv1d=conv1d
    )
    expected_replay = (decoded.t() if conv1d else decoded).to(dtype=torch.float16)
    SqueezeLLMProcessor.process(processor, named)
    expected_diff = weight.to(dtype=torch.float32) - expected_replay.to(
        dtype=torch.float32
    )
    assert torch.equal(named.state['w_wq_diff'], expected_diff)
    assert tuple(named.state["w_wq_diff"].shape) == tuple(expected_diff.shape)


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
@pytest.mark.parametrize(
    "conv1d,limit_mib",
    [(False, 40.0), (True, 40.0)],
)
def test_squeezellm_processor_diff_and_replay_stay_bounded(
    device, conv1d, limit_mib
):
    processor, named, _, decoded = _squeezellm_processor_fixture(
        device, torch.bfloat16, rows=2048, cols=2048, conv1d=conv1d
    )
    ignore = {
        named.weight.data.untyped_storage().data_ptr(),
        decoded.untyped_storage().data_ptr(),
    }
    probe = _IgnoringLiveBytes(ignore)
    with probe:
        SqueezeLLMProcessor.process(processor, named)
    # Base: replay cast plus transposed contiguous copy plus two full FP32
    # casts beside the result; the bounded path holds one replay buffer, the
    # FP32 result and one small diff chunk.
    assert probe.peak <= limit_mib * MIB, (
        f"SqueezeLLM processor held {probe.peak / MIB:.1f} MiB; expected bounded staging"
    )


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_squeezellm_fisher_validation_is_chunked(device):
    rows, cols = 2048, 2048
    fisher = torch.ones((rows, cols), dtype=torch.bfloat16, device=device)
    module = nn.Linear(cols, rows, bias=False, dtype=torch.bfloat16, device=device)
    named = NamedModule(module, "proj", "model.layers.0.proj", layer_index=0)
    processor = object.__new__(SqueezeLLMProcessor)
    processor.squeezellm_fishers = {"model.layers.0.proj": fisher}
    probe = _IgnoringLiveBytes({fisher})
    with probe:
        taken = processor._take_fisher(named)
    # Base allocated a full FP32 Fisher copy plus full-size bool planes.
    assert probe.peak <= MIB, (
        f"Fisher validation held {probe.peak / MIB:.1f} MiB; expected chunked checks"
    )
    assert taken.dtype == torch.bfloat16
    assert taken.untyped_storage().data_ptr() == fisher.untyped_storage().data_ptr()

    bad = torch.ones((rows, cols), dtype=torch.float32, device=device)
    bad[-1, -1] = -1.0
    processor.squeezellm_fishers = {"model.layers.0.proj": bad}
    with pytest.raises(ValueError, match="finite and non-negative"):
        processor._take_fisher(named)
    nan = torch.ones((rows, cols), dtype=torch.float32, device=device)
    nan[0, 0] = float("nan")
    processor.squeezellm_fishers = {"model.layers.0.proj": nan}
    with pytest.raises(ValueError, match="finite and non-negative"):
        processor._take_fisher(named)
