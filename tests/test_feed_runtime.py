# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""FEED runtime glue: real counts, thresholding, staging and diagnostics."""

from __future__ import annotations

from types import SimpleNamespace
from weakref import ref

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.looper.feed_runtime as feed_runtime_module
from gptqmodel import OffloadConfig
from gptqmodel.looper.feed_runtime import FeedRuntime
from gptqmodel.looper.gptq_processor import GPTQProcessor
from gptqmodel.models.module_plan import ModulePlan, ModuleSpec
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
from gptqmodel.quantization.config import CalibrationConfig, FeedConfig, GPTQConfig


pytestmark = [pytest.mark.cpu]


class _IntScalarReadCounter(TorchDispatchMode):
    """Count host scalar reads from integer tensors."""

    def __init__(self):
        super().__init__()
        self.reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            tensor = args[0]
            if tensor.dtype in (torch.int32, torch.int64):
                self.reads += 1
        return func(*args, **(kwargs or {}))


class _RMSNorm(nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.variance_epsilon = eps

    def forward(self, hidden):
        values = hidden.float()
        return values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.variance_epsilon) * self.weight


class _Router(nn.Module):
    def __init__(self, weight: torch.Tensor, top_k: int):
        super().__init__()
        self.weight = nn.Parameter(weight.clone())
        self.top_k = top_k

    def forward(self, hidden):
        logits = F.linear(hidden, self.weight)
        weights, indices = torch.softmax(logits, dim=-1).topk(self.top_k, dim=-1)
        return logits, weights, indices


class _ExpertContainer(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate = nn.Linear(hidden, intermediate, bias=False)
        self.up = nn.Linear(hidden, intermediate, bias=False)
        self.down = nn.Linear(intermediate, hidden, bias=False)


class _Experts(nn.Module):
    def __init__(self, num_experts: int, hidden: int, intermediate: int):
        super().__init__()
        self.act_fn = nn.SiLU()
        for index in range(num_experts):
            self.add_module(str(index), _ExpertContainer(hidden, intermediate))


class _MoE(nn.Module):
    def __init__(self, router: nn.Module, experts: nn.Module):
        super().__init__()
        self.router = router
        self.experts = experts


class _Layer(nn.Module):
    def __init__(self, router: nn.Module, experts: nn.Module):
        super().__init__()
        self.input_layernorm = _RMSNorm(4)
        self.post_attn_layernorm = _RMSNorm(4)
        self.mlp = _MoE(router, experts)


class _Task:
    def __init__(self, module: nn.Module):
        self.module = module
        self.nsamples = 0
        self.batches: list[torch.Tensor] = []

    def add_batch(self, inp, out, **_kwargs):
        self.batches.append(inp.detach().clone())
        self.nsamples += int(inp.shape[0])


class _ExpertsModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.act_fn = nn.SiLU()
        for index in range(4):
            self.add_module(str(index), _ExpertContainer(4, 3))


class _Model:
    def __init__(self):
        self.model = SimpleNamespace(config=SimpleNamespace(model_type="qwen3_moe"))
        specs = {
            "input_layernorm": ModuleSpec("input_layernorm"),
            "post_attn_layernorm": ModuleSpec("post_attn_layernorm"),
            "mlp": ModuleSpec("mlp", ("moe",)),
            "mlp.experts": ModuleSpec("mlp.experts"),
        }
        self._plan = ModulePlan(specs)

    def module_plan(self):
        return self._plan


def _build_fixture(*, gain=(1.0, 1.0, 1.0, 1.0), top_k=1):
    torch.manual_seed(7)
    hidden = 4
    router = _Router(torch.eye(hidden), top_k=top_k)
    experts = _ExpertsModule()
    layer = _Layer(router, experts)
    layer.input_layernorm.weight.data.fill_(3.0)
    layer.post_attn_layernorm.weight.data.copy_(torch.tensor(gain, dtype=torch.float32))
    return layer, experts


def _register(runtime, layer, experts, real_counts):
    tasks = {}
    for expert_index in range(4):
        for role in ("gate", "up", "down"):
            task = _Task(getattr(experts, str(expert_index)).get_submodule(role))
            task.nsamples = int(real_counts[expert_index])
            name = f"mlp.experts.{expert_index}.{role}"
            tasks[name] = task
            runtime.register_task(
                layer_index=0,
                container="mlp.experts",
                expert_index=expert_index,
                roles=(role,),
                task_name=name,
                task=task,
            )
    return tasks


def _subset(tasks, roles, indices=range(4)):
    subset = {}
    for expert_index in indices:
        for role in roles:
            name = f"mlp.experts.{expert_index}.{role}"
            subset[name] = SimpleNamespace(
                state={
                    "is_routed_expert": True,
                    "moe_container": "mlp.experts",
                    "moe_expert_index": expert_index,
                    "projection_roles": (role,),
                }
            )
    return subset


def test_feed_runtime_thresholds_norm_and_down_staging():
    layer, experts = _build_fixture(gain=(1.0, 2.0, 3.0, 4.0))
    runtime = FeedRuntime(FeedConfig(tau=2, chunk_rows=8))
    real_counts = (0, 1, 2, 3)
    tasks = _register(runtime, layer, experts, real_counts=real_counts)
    model = _Model()

    runtime.complete_subset(
        layer_module=layer,
        subset=_subset(tasks, ("gate", "up")),
        layer_index=0,
        model=model,
    )
    diagnostics = runtime.diagnostics["0:mlp.experts"]
    assert diagnostics["augmented_experts"] == [0, 1]
    assert diagnostics["real_samples"] == {
        "mlp.experts.0": 0,
        "mlp.experts.1": 1,
        "mlp.experts.2": 2,
        "mlp.experts.3": 3,
    }
    assert diagnostics["candidate_pairs"] == 12
    assert diagnostics["zero_differences"] == 0
    assert diagnostics["target_hits"] == 12
    assert diagnostics["synthetic_rows"] == 6

    # Experts at or above tau stay byte-for-byte untouched.
    for expert_index in (2, 3):
        for role in ("gate", "up", "down"):
            task = tasks[f"mlp.experts.{expert_index}.{role}"]
            assert task.nsamples == (0, 1, 2, 3)[expert_index]
            assert task.batches == []

    gain = torch.tensor([1.0, 2.0, 3.0, 4.0])
    expected_by_expert = {}
    for expert_index in (0, 1):
        expected_rows = []
        for target in range(4):
            for competitor in range(4):
                if target == competitor:
                    continue
                diff = torch.zeros(4)
                diff[target] = 1.0
                diff[competitor] = -1.0
                vector = diff / torch.sqrt(diff.square().mean() + 1e-6) * gain
                logits = vector
                selected = int(logits.argmax())
                if selected == expert_index:
                    expected_rows.append(vector)
        expected = torch.stack(expected_rows)
        expected_by_expert[expert_index] = expected
        gate_task = tasks[f"mlp.experts.{expert_index}.gate"]
        up_task = tasks[f"mlp.experts.{expert_index}.up"]
        assert len(gate_task.batches) == 1
        assert torch.equal(gate_task.batches[0], up_task.batches[0])
        torch.testing.assert_close(gate_task.batches[0], expected, atol=1e-6, rtol=1e-6)
        assert gate_task.nsamples == real_counts[expert_index] + expected.shape[0]
        assert gate_task.feed_augmented is True
        assert gate_task.feed_real_nsamples == real_counts[expert_index]

    # Down rows were staged while the down subset has not run yet.
    assert all(tasks[f"mlp.experts.{index}.down"].batches == [] for index in (0, 1))

    runtime.complete_subset(
        layer_module=layer,
        subset=_subset(tasks, ("down",), indices=(0, 1)),
        layer_index=0,
        model=model,
    )
    for expert_index in (0, 1):
        expert = experts.get_submodule(str(expert_index))
        expected_rows = expected_by_expert[expert_index]
        expected_intermediate = F.silu(expected_rows @ expert.gate.weight.t()) * (expected_rows @ expert.up.weight.t())
        down_task = tasks[f"mlp.experts.{expert_index}.down"]
        assert len(down_task.batches) == 1
        torch.testing.assert_close(down_task.batches[0], expected_intermediate, atol=1e-6, rtol=1e-6)
        assert down_task.feed_augmented is True
        assert down_task.feed_real_nsamples == real_counts[expert_index]


def test_feed_runtime_reject_target_miss_and_zero_tau():
    layer, experts = _build_fixture(gain=(-1.0, 1.0, 1.0, 1.0))
    runtime = FeedRuntime(FeedConfig(tau=2, chunk_rows=8, reject_target_miss=True))
    tasks = _register(runtime, layer, experts, real_counts=[0, 1, 2, 3])
    model = _Model()

    runtime.complete_subset(
        layer_module=layer,
        subset=_subset(tasks, ("gate", "up")),
        layer_index=0,
        model=model,
    )
    diagnostics = runtime.diagnostics["0:mlp.experts"]
    # Negative gain flips the first router coordinate, so the target-miss
    # branch drops every candidate that would otherwise land on expert 0.
    assert diagnostics["target_hits"] == 6
    assert diagnostics["synthetic_rows"] == 2
    assert tasks["mlp.experts.0.gate"].batches == []
    assert tasks["mlp.experts.1.gate"].batches[0].shape[0] == 2

    control = FeedRuntime(FeedConfig(tau=2, chunk_rows=8))
    control_tasks = _register(control, layer, experts, real_counts=[0, 1, 2, 3])
    control.complete_subset(
        layer_module=layer,
        subset=_subset(control_tasks, ("gate", "up")),
        layer_index=0,
        model=model,
    )
    control_expert0 = sum(batch.shape[0] for batch in control_tasks["mlp.experts.0.gate"].batches)
    control_expert1 = sum(batch.shape[0] for batch in control_tasks["mlp.experts.1.gate"].batches)
    assert control_expert0 == 3
    assert control_expert1 == 4

    runtime = FeedRuntime(FeedConfig(tau=0))
    tasks = _register(runtime, layer, experts, real_counts=[0, 1, 2, 3])
    runtime.complete_subset(
        layer_module=layer,
        subset=_subset(tasks, ("gate", "up")),
        layer_index=0,
        model=model,
    )
    assert runtime.diagnostics["0:mlp.experts"]["augmented_experts"] == []
    assert all(not task.batches for task in tasks.values())


@pytest.mark.parametrize("reject_target_miss", [False, True])
def test_feed_runtime_reads_hit_count_once_per_chunk(
    monkeypatch,
    reject_target_miss,
):
    layer, experts = _build_fixture(gain=(-1.0, 1.0, 1.0, 1.0))
    runtime = FeedRuntime(
        FeedConfig(
            tau=2,
            chunk_rows=4,
            reject_target_miss=reject_target_miss,
        )
    )
    tasks = _register(runtime, layer, experts, real_counts=[0, 1, 2, 3])
    model = _Model()

    yielded = []
    original = feed_runtime_module.iter_feed_chunks

    def recording_iter_feed_chunks(*args, **kwargs):
        for chunk in original(*args, **kwargs):
            yielded.append(chunk)
            yield chunk

    monkeypatch.setattr(
        feed_runtime_module,
        "iter_feed_chunks",
        recording_iter_feed_chunks,
    )
    counter = _IntScalarReadCounter()
    with counter:
        runtime.complete_subset(
            layer_module=layer,
            subset=_subset(tasks, ("gate", "up")),
            layer_index=0,
            model=model,
        )

    # Each chunk reads the skipped-pair count and the hit count once. The
    # runtime must consume the iterator's count rather than rescanning `hit`.
    assert len(yielded) >= 2
    assert counter.reads == 2 * len(yielded)

    diagnostics = runtime.diagnostics["0:mlp.experts"]
    expected_hits = sum(int(chunk.hit.sum().item()) for chunk in yielded)
    assert expected_hits == 6
    assert diagnostics["target_hits"] == expected_hits
    assert diagnostics["candidate_pairs"] == 12
    assert diagnostics["synthetic_rows"] == (2 if reject_target_miss else 7)

    rows_by_expert = {
        expert_index: sum(batch.shape[0] for batch in tasks[f"mlp.experts.{expert_index}.gate"].batches)
        for expert_index in range(4)
    }
    if reject_target_miss:
        assert rows_by_expert == {0: 0, 1: 2, 2: 0, 3: 0}
    else:
        assert rows_by_expert == {0: 3, 1: 4, 2: 0, 3: 0}


def test_feed_runtime_rejects_unsupported_model_type():
    layer, experts = _build_fixture()
    runtime = FeedRuntime(FeedConfig(tau=None))
    tasks = _register(runtime, layer, experts, real_counts=[0, 1, 2, 3])
    model = _Model()
    model.model.config.model_type = "unknown_moe"
    with pytest.raises(ValueError, match="unsupported model_type"):
        runtime.complete_subset(
            layer_module=layer,
            subset=_subset(tasks, ("gate", "up")),
            layer_index=0,
            model=model,
        )


def test_feed_runtime_keeps_real_count_across_synthetic_chunks():
    layer, experts = _build_fixture()
    runtime = FeedRuntime(FeedConfig(tau=None, chunk_rows=4))
    tasks = _register(runtime, layer, experts, real_counts=[2, 2, 2, 2])
    runtime.complete_subset(
        layer_module=layer,
        subset=_subset(tasks, ("gate", "up")),
        layer_index=0,
        model=_Model(),
    )
    task = tasks["mlp.experts.1.gate"]
    assert len(task.batches) > 1
    synthetic = sum(batch.shape[0] for batch in task.batches)
    assert synthetic == 3
    assert task.feed_real_nsamples == 2
    assert task.feed_synthetic_nsamples == synthetic
    assert task.nsamples == 2 + synthetic


def test_feed_runtime_uses_live_named_module_after_source_release():
    layer, experts = _build_fixture()
    runtime = FeedRuntime(FeedConfig(tau=None, chunk_rows=8))
    tasks = _register(runtime, layer, experts, real_counts=[0, 0, 0, 0])
    for task in tasks.values():
        live = task.module
        task._named_module = SimpleNamespace(module=live)
        task.module = nn.Linear(
            live.in_features,
            live.out_features,
            bias=False,
            device="meta",
            dtype=live.weight.dtype,
        )
        assert task.module.weight.is_meta

    runtime.complete_subset(
        layer_module=layer,
        subset=_subset(tasks, ("gate", "up")),
        layer_index=0,
        model=_Model(),
    )
    runtime.complete_subset(
        layer_module=layer,
        subset=_subset(tasks, ("down",)),
        layer_index=0,
        model=_Model(),
    )
    assert runtime.diagnostics["0:mlp.experts"]["synthetic_rows"] > 0
    assert tasks["mlp.experts.0.down"].batches[0].shape[0] > 0


def test_feed_runtime_uses_per_expert_activation_host():
    class _ChildActivationExperts(nn.Module):
        def __init__(self):
            super().__init__()
            for index in range(4):
                child = _ExpertContainer(4, 3)
                child.act_fn = nn.GELU()
                self.add_module(str(index), child)

    layer, _ = _build_fixture()
    experts = _ChildActivationExperts()
    layer.mlp.experts = experts
    runtime = FeedRuntime(FeedConfig(tau=None, chunk_rows=8))
    tasks = _register(runtime, layer, experts, real_counts=[0, 0, 0, 0])
    runtime.complete_subset(
        layer_module=layer,
        subset=_subset(tasks, ("gate", "up")),
        layer_index=0,
        model=_Model(),
    )
    runtime.complete_subset(
        layer_module=layer,
        subset=_subset(tasks, ("down",), indices=(0, 1, 2, 3)),
        layer_index=0,
        model=_Model(),
    )
    rows = tasks["mlp.experts.0.gate"].batches[0]
    expert = experts.get_submodule("0")
    expected = F.gelu(rows @ expert.gate.weight.t()) * (rows @ expert.up.weight.t())
    torch.testing.assert_close(tasks["mlp.experts.0.down"].batches[0], expected, atol=1e-6, rtol=1e-6)


def test_feed_layer_cleanup_releases_tasks_and_preserves_diagnostics():
    processor = GPTQProcessor(
        tokenizer=None,
        qcfg=GPTQConfig(feed=FeedConfig(tau=None, chunk_rows=4), offload=OffloadConfig(enabled=False)),
        calibration=CalibrationConfig(),
    )
    layer, experts = _build_fixture()
    tasks = _register(processor._feed_runtime, layer, experts, real_counts=[0, 1, 2, 3])
    processor.tasks.update(tasks)
    for roles in (("gate", "up"), ("down",)):
        processor.complete_feed_capture(
            layer_module=layer,
            subset=_subset(tasks, roles),
            layer_index=0,
            model=_Model(),
        )

    down_task = ref(tasks["mlp.experts.0.down"])
    del tasks
    assert down_task() is not None
    processor.clear_cache_data()
    assert down_task() is None
    assert processor.feed_diagnostics["0:mlp.experts"]["synthetic_rows"] == 12


def test_feed_uses_activation_dtype_for_packed_forward_modules():
    layer, experts = _build_fixture()
    layer.to(dtype=torch.bfloat16)

    def check_norm_input(_module, inputs):
        assert inputs[0].dtype == torch.bfloat16

    layer.post_attn_layernorm.register_forward_pre_hook(check_norm_input)
    layer.post_attn_layernorm(torch.ones(1, 4, dtype=torch.bfloat16))
    runtime = FeedRuntime(FeedConfig(tau=None, chunk_rows=4))
    tasks = _register(runtime, layer, experts, real_counts=[0, 0, 0, 0])
    weights = {}
    for name, task in tasks.items():
        weight = task.module.weight.detach().to(torch.float8_e4m3fn)
        weights[name] = weight.to(torch.bfloat16)
        live = TorchFP8Linear(
            bits=8,
            group_size=-1,
            desc_act=False,
            sym=True,
            in_features=task.module.in_features,
            out_features=task.module.out_features,
            bias=False,
            format="float8_e4m3fn",
            weight_scale_method="tensor",
            register_buffers=False,
        )
        live.register_buffer("weight", weight)
        live.register_buffer("weight_scale_inv", torch.ones(1))
        live.bias = None
        task._named_module = SimpleNamespace(module=live)
        task.module.to("meta")

    for roles in (("gate", "up"), ("down",)):
        runtime.complete_subset(layer_module=layer, subset=_subset(tasks, roles), layer_index=0, model=_Model())

    for index in range(4):
        prefix = f"mlp.experts.{index}"
        rows = torch.cat(tasks[f"{prefix}.gate"].batches)
        gate = F.linear(rows, weights[f"{prefix}.gate"])
        up = F.linear(rows, weights[f"{prefix}.up"])
        down_rows = torch.cat(tasks[f"{prefix}.down"].batches)
        assert rows.dtype == down_rows.dtype == torch.bfloat16
        assert torch.equal(down_rows, F.silu(gate) * up)
