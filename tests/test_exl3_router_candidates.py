import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.utils.exl3_router_candidates import (
    bind_sigmoid_grouped_router_recovery,
    bind_softmax_router_recovery,
    learned_router_ranked_choices,
    zero_route_recovery_context,
)


class _Router(nn.Module):
    def __init__(
        self,
        *,
        experts: int = 8,
        groups: int = 1,
        topk_groups: int = 1,
    ) -> None:
        super().__init__()
        self.register_buffer("e_score_correction_bias", torch.zeros(experts))
        self.num_group = groups
        self.topk_group = topk_groups


def test_learned_router_ranking_fails_without_explicit_score_function() -> None:
    router = _Router()
    with pytest.raises(RuntimeError, match="explicit score function"):
        learned_router_ranked_choices(
            router,
            torch.randn(3, 8),
            rank_max=8,
        )


def test_sigmoid_grouped_router_ranking_matches_selected_topk() -> None:
    router = _Router(groups=2, topk_groups=1)
    bind_sigmoid_grouped_router_recovery(router)
    logits = torch.tensor(
        [
            [8.0, 7.0, 6.0, 5.0, 1.0, 0.0, -1.0, -2.0],
            [0.0, 1.0, 2.0, 3.0, 8.0, 7.0, 6.0, 5.0],
        ]
    )
    selected = torch.tensor([[0, 1], [4, 5]])

    scores, indices = learned_router_ranked_choices(
        router,
        logits,
        rank_max=4,
        selected_indices=selected,
    )

    assert scores.shape == indices.shape == (2, 4)
    assert torch.equal(indices[:, :2], selected)


def test_sigmoid_group_policy_uses_top2_sum_instead_of_group_maximum() -> None:
    router = _Router(groups=2, topk_groups=1)
    bind_sigmoid_grouped_router_recovery(router)
    logits = torch.tensor(
        [[10.0, -10.0, -10.0, -10.0, 0.5, 0.5, -10.0, -10.0]]
    )

    _scores, indices = learned_router_ranked_choices(
        router,
        logits,
        rank_max=4,
        selected_indices=torch.tensor([[4, 5]], dtype=torch.int64),
    )

    # Group zero has the single largest expert, but group one's two strongest
    # sigmoid scores have the larger sum and therefore win GLM's group gate.
    assert set(indices[0].tolist()) == {4, 5, 6, 7}


def test_learned_router_ranking_rejects_live_topk_mismatch() -> None:
    router = _Router()
    bind_sigmoid_grouped_router_recovery(router)
    with pytest.raises(RuntimeError, match="does not reproduce"):
        learned_router_ranked_choices(
            router,
            torch.arange(8, dtype=torch.float32).reshape(1, 8),
            rank_max=8,
            selected_indices=torch.tensor([[0, 1]]),
        )


def test_learned_router_ranking_rejects_non_integer_live_indices() -> None:
    router = _Router()
    bind_sigmoid_grouped_router_recovery(router)
    with pytest.raises(RuntimeError, match="invalid geometry"):
        learned_router_ranked_choices(
            router,
            torch.arange(8, dtype=torch.float32).reshape(1, 8),
            rank_max=8,
            selected_indices=torch.tensor([[6.0, 7.0]]),
        )


def test_live_topk_is_authoritative_across_tied_candidate_widths() -> None:
    router = _Router(experts=256)
    bind_sigmoid_grouped_router_recovery(router)
    logits = torch.zeros((1, 256), dtype=torch.float32)
    live = torch.topk(
        torch.sigmoid(logits),
        k=2,
        dim=-1,
        sorted=False,
    ).indices

    _scores, indices = learned_router_ranked_choices(
        router,
        logits,
        rank_max=4,
        selected_indices=live,
    )

    assert set(indices[0, :2].tolist()) == set(live[0].tolist())
    assert not set(indices[0, :2].tolist()).intersection(
        indices[0, 2:].tolist()
    )


class _LiveTensorProbe(TorchDispatchMode):
    """Peak live tensor storage allocated by Torch ops inside one call."""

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
        self.peak = max(self.peak, self.live_bytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _grouped_choice_scores(router, logits):
    scores = torch.sigmoid(logits.float())
    bias = getattr(router, "e_score_correction_bias", None)
    if bias is not None:
        scores = scores + bias.to(device=scores.device, dtype=torch.float32)
    policy = getattr(router, "_gptqmodel_recovery_group_policy", None)
    if policy is None:
        return scores
    num_groups = policy["num_groups"]
    experts_per_group = scores.shape[-1] // num_groups
    group_scores = (
        scores.view(-1, num_groups, experts_per_group)
        .topk(2, dim=-1)[0]
        .sum(dim=-1)
    )
    group_indices = torch.topk(
        group_scores,
        k=policy["topk_groups"],
        dim=-1,
        sorted=False,
    ).indices
    group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
    group_mask.scatter_(1, group_indices, True)
    mask = (
        group_mask.unsqueeze(-1)
        .expand(-1, num_groups, experts_per_group)
        .reshape_as(scores)
    )
    return scores.masked_fill(~mask, float("-inf"))


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_grouped_router_ranking_bounds_transient_scores(dtype) -> None:
    torch.manual_seed(1801)
    router = _Router(experts=256, groups=8, topk_groups=4)
    bind_sigmoid_grouped_router_recovery(router)
    if dtype is torch.bfloat16:
        distinct = torch.arange(
            0x3F00, 0x4000, dtype=torch.int16
        ).view(torch.bfloat16)
        logits = distinct.expand(8192, 256).contiguous()
    else:
        logits = torch.randn((8192, 256), dtype=dtype)
    masked = _grouped_choice_scores(router, logits)
    selected = torch.topk(masked, 2, dim=-1, sorted=False).indices
    oracle_scores, oracle_indices = torch.sort(
        masked, dim=-1, descending=True, stable=True
    )

    probe = _LiveTensorProbe(
        ignore=(logits, router.e_score_correction_bias)
    )
    with probe:
        scores, indices = learned_router_ranked_choices(
            router,
            logits,
            rank_max=12,
            selected_indices=selected,
        )
    assert probe.peak < 25 * 1024 * 1024
    assert torch.equal(indices, oracle_indices[:, :12])
    assert torch.equal(scores, oracle_scores[:, :12])


def test_softmax_router_ranking_bounds_transient_scores() -> None:
    torch.manual_seed(1802)
    router = nn.Module()
    bind_softmax_router_recovery(router)
    logits = torch.randn((8192, 256))
    scores_oracle = torch.softmax(logits, dim=-1, dtype=torch.float32)
    selected = torch.topk(scores_oracle, 2, dim=-1, sorted=False).indices
    oracle_scores, oracle_indices = torch.sort(
        scores_oracle, dim=-1, descending=True, stable=True
    )

    probe = _LiveTensorProbe(ignore=(logits,))
    with probe:
        scores, indices = learned_router_ranked_choices(
            router,
            logits,
            rank_max=12,
            selected_indices=selected,
        )
    assert probe.peak < 24 * 1024 * 1024
    assert torch.equal(indices, oracle_indices[:, :12])
    assert torch.equal(scores, oracle_scores[:, :12])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_grouped_router_ranking_bounds_cuda_scores() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(1803)
    router = _Router(experts=256, groups=8, topk_groups=4).to(device)
    bind_sigmoid_grouped_router_recovery(router)
    distinct = torch.arange(
        0x3F00, 0x4000, dtype=torch.int16
    ).view(torch.bfloat16).to(device)
    logits = distinct.expand(8192, 256).contiguous()
    masked = _grouped_choice_scores(router, logits)
    selected = torch.topk(masked, 2, dim=-1, sorted=False).indices
    oracle_scores, oracle_indices = torch.sort(
        masked, dim=-1, descending=True, stable=True
    )

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated(device)
    scores, indices = learned_router_ranked_choices(
        router,
        logits,
        rank_max=12,
        selected_indices=selected,
    )
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(device) - baseline
    assert peak < 25 * 1024 * 1024
    assert torch.equal(indices, oracle_indices[:, :12])
    assert torch.equal(scores, oracle_scores[:, :12])


class _RecoveryCapture:
    def __init__(self, columns: int, natural: int) -> None:
        self.columns = columns
        self.nsamples = natural
        self.H = None
        device = torch.device("cpu")
        self._device_hessian_partials = {
            device: torch.eye(columns, dtype=torch.float32).mul(natural)
        }
        self._device_sample_counts = {device: natural}
        self._hessian_dirty = True
        self._final_hessian_device_hint = device


def _capture_rows_hook(capture: _RecoveryCapture):
    def hook(_module, inputs, _output):
        values = inputs[0].reshape(-1, capture.columns).float()
        device = next(iter(capture._device_hessian_partials))
        capture._device_hessian_partials[device].add_(values.T @ values)
        count = int(values.shape[0])
        capture._device_sample_counts[device] += count
        capture.nsamples += count

    return hook


class _RecoveryRouter(nn.Module):
    def __init__(self, hidden: int, experts: int = 13) -> None:
        super().__init__()
        self.hidden_dim = hidden
        self.top_k = 6
        self.weight = nn.Parameter(torch.zeros(experts, hidden))
        self.register_buffer(
            "e_score_correction_bias", torch.zeros(experts)
        )
        self.score_fn = torch.sigmoid
        self.next_logits = None

    def forward(self, hidden_states: torch.Tensor):
        flat = hidden_states.reshape(-1, self.hidden_dim)
        logits = self.next_logits.expand(flat.shape[0], -1).to(flat.device)
        scores = self.score_fn(logits)
        indices = torch.topk(
            scores + self.e_score_correction_bias,
            self.top_k,
            dim=-1,
            sorted=False,
        ).indices
        return logits, scores.gather(1, indices), indices


class _RecoveryExpert(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, 3, bias=False)
        self.up_proj = nn.Linear(hidden, 3, bias=False)
        self.down_proj = nn.Linear(3, hidden, bias=False)


class _RecoveryMLP(nn.Module):
    def __init__(self, hidden: int, experts: int = 13) -> None:
        super().__init__()
        self.gate = _RecoveryRouter(hidden, experts)
        self.experts = nn.ModuleList(
            [_RecoveryExpert(hidden) for _ in range(experts)]
        )
        self.act_fn = F.silu
        self.limit = 2.5


def _rank_logits(hidden: int, experts: int, expert: int, rank: int):
    order = [index for index in range(experts) if index != expert]
    order.insert(rank - 1, expert)
    values = torch.zeros(experts)
    values[order] = torch.arange(experts, 0, -1, dtype=torch.float32)
    return values


def _run_recovery_batches(
    *,
    hidden: int,
    batches: list[tuple[int, torch.Tensor]],
    natural: int = 0,
) -> dict[str, object]:
    experts = 13
    layer = nn.Module()
    layer.mlp = _RecoveryMLP(hidden, experts)
    model = SimpleNamespace(
        model=SimpleNamespace(
            model=SimpleNamespace(layers=nn.ModuleList([layer]))
        )
    )
    subset = {
        f"mlp.experts.6.{projection}": SimpleNamespace(
            full_name=f"model.layers.0.mlp.experts.6.{projection}"
        )
        for projection in ("gate_proj", "up_proj")
    }
    task_names = tuple(sorted(subset))
    captures = {
        name: _RecoveryCapture(hidden, natural) for name in task_names
    }
    processor = SimpleNamespace(
        tasks={
            name: {
                "route_evidence": {"expert_route_count": natural},
                "capture": captures[name],
            }
            for name in task_names
        }
    )
    handles = []
    for name in task_names:
        projection = name.rsplit(".", 1)[-1]
        handles.append(
            getattr(layer.mlp.experts[6], projection).register_forward_hook(
                _capture_rows_hook(captures[name])
            )
        )
    try:
        with zero_route_recovery_context(
            model,
            looper=SimpleNamespace(
                _set_processor_hooks_paused=lambda *_args: None
            ),
            processor=processor,
            layer_module=layer,
            subset=subset,
            task_names=task_names,
        ):
            for rank, inputs in batches:
                layer.mlp.gate.next_logits = _rank_logits(
                    hidden, experts, 6, rank
                )
                layer.mlp.gate(inputs)
    finally:
        for handle in handles:
            handle.remove()
    return {
        "summary": processor.tasks[task_names[0]]["zero_route_recovery_capture"],
        "captures": captures,
    }


def test_recovery_capture_trims_unselectable_higher_rank_rows() -> None:
    hidden = 1024
    rows = 1024
    torch.manual_seed(1804)
    rank8 = torch.randn((1, rows, hidden))
    rank7 = torch.randn((1, rows, hidden))
    probe = _LiveTensorProbe(ignore=(rank8, rank7))
    with probe:
        result = _run_recovery_batches(
            hidden=hidden,
            batches=[(8, rank8), (7, rank7)],
        )
    assert probe.peak < 24 * 1024 * 1024
    summary = result["summary"]
    assert summary["candidate_rank_histogram"]["7"] == rows
    assert summary["candidate_rank_histogram"]["8"] == 0
    assert summary["candidate_rows_selected"] == rows

    expected = rank7.reshape(-1, hidden).double()
    expected = expected.T @ expected
    for capture in result["captures"].values():
        observed = next(iter(capture._device_hessian_partials.values()))
        error = (
            torch.linalg.norm(observed.double() - expected)
            / torch.linalg.norm(expected)
        )
        assert error.item() < 1e-6


def test_recovery_capture_fills_shortfall_from_next_rank() -> None:
    hidden = 1024
    torch.manual_seed(1805)
    rank7 = torch.randn((1, 300, hidden))
    rank8 = torch.randn((1, 724, hidden))
    result = _run_recovery_batches(
        hidden=hidden,
        batches=[(7, rank7), (8, rank8)],
    )
    summary = result["summary"]
    assert summary["candidate_rank_histogram"]["7"] == 300
    assert summary["candidate_rank_histogram"]["8"] == 724
    assert summary["candidate_rows_selected"] == 1024
    selected = torch.cat(
        (
            rank7.reshape(-1, hidden).double(),
            rank8.reshape(-1, hidden).double(),
        ),
        dim=0,
    )
    expected = selected.T @ selected
    for capture in result["captures"].values():
        observed = next(iter(capture._device_hessian_partials.values()))
        error = (
            torch.linalg.norm(observed.double() - expected)
            / torch.linalg.norm(expected)
        )
        assert error.item() < 1e-6


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_router_rejects_overflow_after_correction(device, live):
    router = _Router(experts=3).to(device)
    router.score_fn = nn.Identity()
    router.e_score_correction_bias[0] = 2e38
    logits = torch.tensor([[2e38, 2.0, 1.0]], device=device)
    selected = torch.tensor([[0]], device=device) if live else None
    with pytest.raises(RuntimeError, match="non-finite"):
        learned_router_ranked_choices(router, logits, rank_max=2, selected_indices=selected)
