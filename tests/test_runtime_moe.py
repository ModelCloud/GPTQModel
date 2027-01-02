# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned MoE expert dispatch matches the framework numerically."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import transformers.integrations.moe as framework

from gptqmodel.models.ports.runtime import moe as package


class _Experts(nn.Module):
    """Minimal experts module: 3-D gate_up/down weights and the standard gate."""

    def __init__(self, num_experts=4, hidden=8, intermediate=6, *, has_bias=False, is_transposed=False):
        super().__init__()
        self.num_experts = num_experts
        self.has_gate = True
        self.has_bias = has_bias
        self.has_post_expert_norm = False
        self.is_transposed = is_transposed
        self._is_expert_parallel = False
        self.act_fn = nn.SiLU()
        shape = (num_experts, hidden, 2 * intermediate) if is_transposed else (num_experts, 2 * intermediate, hidden)
        self.gate_up_proj = nn.Parameter(torch.randn(*shape))
        down_shape = (num_experts, intermediate, hidden) if is_transposed else (num_experts, hidden, intermediate)
        self.down_proj = nn.Parameter(torch.randn(*down_shape))
        if has_bias:
            self.gate_up_proj_bias = nn.Parameter(torch.randn(num_experts, 2 * intermediate))
            self.down_proj_bias = nn.Parameter(torch.randn(num_experts, hidden))

    def _apply_gate(self, gate_up_out):
        gate, up = gate_up_out.chunk(2, dim=-1)
        return self.act_fn(gate) * up


def _inputs(tokens=6, top_k=2, hidden=8, experts=4):
    generator = torch.Generator().manual_seed(0)
    hidden_states = torch.randn(tokens, hidden, generator=generator)
    top_k_index = torch.randint(0, experts, (tokens, top_k), generator=generator)
    top_k_weights = torch.rand(tokens, top_k, generator=generator)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    return hidden_states, top_k_index, top_k_weights


@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("is_transposed", [False, True])
def test_batched_mm_matches_the_framework(has_bias, is_transposed):
    torch.manual_seed(0)
    experts = _Experts(has_bias=has_bias, is_transposed=is_transposed)
    hidden, index, weights = _inputs()

    expected = framework.batched_mm_experts_forward(experts, hidden, index, weights)
    actual = package.batched_mm_experts_forward(experts, hidden, index, weights)

    assert torch.equal(actual, expected)


@pytest.fixture
def force_fallback(monkeypatch):
    """CPU tensors may not satisfy grouped_mm's alignment rules; both paths then use the fallback."""
    monkeypatch.setattr(package, "_can_use_grouped_mm", lambda *args: False)
    monkeypatch.setattr(framework, "_can_use_grouped_mm", lambda *args: False)


def test_grouped_mm_matches_the_framework(force_fallback):
    torch.manual_seed(0)
    experts = _Experts()
    hidden, index, weights = _inputs()

    expected = framework.grouped_mm_experts_forward(experts, hidden, index, weights)
    actual = package.grouped_mm_experts_forward(experts, hidden, index, weights)

    assert torch.equal(actual, expected)


def test_grouped_mm_fallback_op_is_registered_under_the_package_namespace():
    assert hasattr(torch.ops.gptqmodel, "grouped_mm_fallback")
    # The package must not register into another library's namespace.
    assert not hasattr(torch.ops.gptqmodel, "not_a_real_op")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_weighted_sum_matches_the_framework(dtype):
    rows = torch.randn(5, 3, 4, dtype=dtype)
    weights = torch.rand(5, 3, dtype=dtype)
    assert torch.equal(package._weighted_sum(rows, weights), framework._weighted_sum(rows, weights))


def test_weighted_sum_chunks_when_gradients_are_enabled():
    rows = torch.randn(64, 2, 8, requires_grad=True)
    weights = torch.rand(64, 2)
    expected = framework._weighted_sum(rows, weights, chunk_bytes=512)
    actual = package._weighted_sum(rows, weights, chunk_bytes=512)
    assert torch.equal(actual, expected)
    actual.sum().backward()
    assert rows.grad is not None


def test_batched_linear_matches_the_framework():
    generator = torch.Generator().manual_seed(3)
    x = torch.randn(5, 7, generator=generator)
    w = torch.randn(5, 9, 7, generator=generator)
    b = torch.randn(5, 9, generator=generator)
    assert torch.equal(package._batched_linear(x, w, b), framework._batched_linear(x, w, b))
    assert torch.equal(
        package._batched_linear(x, w.transpose(1, 2), b, is_transposed=True),
        framework._batched_linear(x, w.transpose(1, 2), b, is_transposed=True),
    )


class _Decorated(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_experts = 4
        self.has_gate = True
        self.has_bias = False
        self.has_post_expert_norm = False
        self.is_transposed = False
        self._is_expert_parallel = False
        self.act_fn = nn.SiLU()
        self.gate_up_proj = nn.Parameter(torch.randn(4, 12, 8))
        self.down_proj = nn.Parameter(torch.randn(4, 8, 6))

    def _apply_gate(self, gate_up_out):
        gate, up = gate_up_out.chunk(2, dim=-1)
        return self.act_fn(gate) * up

    def forward(self, hidden_states, top_k_index, top_k_weights):
        raise AssertionError("the eager forward must be replaced by the decorator")


@pytest.mark.parametrize("implementation", ["eager", "batched_mm", "grouped_mm"])
def test_decorator_dispatches_like_the_framework(implementation, force_fallback):
    config = SimpleNamespace(_experts_implementation=implementation)

    torch.manual_seed(5)
    ours_cls = package.use_experts_implementation(type("NativeExperts", (_Decorated,), {}))
    ours = ours_cls(SimpleNamespace(experts_plan=package.resolve_experts(implementation)))

    torch.manual_seed(5)
    theirs_cls = framework.use_experts_implementation(type("ReferenceExperts", (_Decorated,), {}))
    theirs = theirs_cls(config)

    hidden, index, weights = _inputs()
    if implementation == "eager":
        # Both decorators keep the original forward, which asserts here.
        with pytest.raises(AssertionError):
            ours(hidden, index, weights)
        with pytest.raises(AssertionError):
            theirs(hidden, index, weights)
        return

    assert torch.equal(ours(hidden, index, weights), theirs(hidden, index, weights))


def test_unknown_implementation_raises():
    with pytest.raises(KeyError, match="not a valid experts implementation"):
        package.resolve_experts("not_an_implementation")


def test_registry_matches_the_framework_keys():
    assert set(package.ALL_EXPERTS_FUNCTIONS) == set(framework.ALL_EXPERTS_FUNCTIONS)


def test_can_use_grouped_mm_agrees_with_the_framework():
    x = torch.randn(4, 8, dtype=torch.bfloat16)
    w = torch.randn(2, 8, 6, dtype=torch.bfloat16)
    offs = torch.tensor([2, 4], dtype=torch.int32)
    assert package._can_use_grouped_mm(x, w, offs) == framework._can_use_grouped_mm(x, w, offs)


def test_expert_plan_nested_restore_and_decode_scope(monkeypatch):
    from contextvars import Context
    from copy import deepcopy

    from gptqmodel.models.ports.runtime.configuration import ConfigBase
    from gptqmodel.models.ports.runtime.model_base import ModelBase

    class Branch(ConfigBase):
        sub_configs = {"child": ConfigBase}

    root = Branch()
    root.child = Branch()
    root.child.child = ConfigBase()
    root.resolved_experts = package.EXPERTS.GROUPED_MM
    root.child.child.resolved_experts = "eager"
    model = SimpleNamespace(config=root)
    snapshot = ModelBase.get_experts_implementation(model)
    assert snapshot == {"": "grouped_mm", "child": "grouped_mm", "child.child": "eager"}
    ModelBase.set_experts_implementation(model, "batched_mm")
    ModelBase.set_experts_implementation(model, snapshot)
    assert ModelBase.get_experts_implementation(model) == snapshot
    with pytest.raises(KeyError):
        ModelBase.set_experts_implementation(model, {"": "eager", "child": "unknown"})
    assert ModelBase.get_experts_implementation(model) == snapshot
    assert "experts_plan" not in root.to_dict()

    class Probe(package.ExpertsInterface):
        _global_mapping = {"grouped_mm": lambda layer, x: x + 1, "batched_mm": lambda layer, x: x + 2}

    @package.use_experts_implementation(experts_interface=Probe())
    class Experts(nn.Module):
        def __init__(self, config):
            super().__init__()

        def forward(self, x):
            return x

    module = Experts(root.child)
    other = deepcopy(module)
    assert other.config is not module.config
    assert other.config.experts_plan.interface is module.config.experts_plan.interface
    monkeypatch.setattr(Probe, "get_interface", lambda *a: pytest.fail("registry consulted in forward"))
    x = torch.tensor(0)
    compiled = torch.compile(module, backend="eager", fullgraph=True)
    assert compiled(x) == 1
    with pytest.raises(RuntimeError, match="abort"):
        with package.decode_experts(root):
            assert module(x) == compiled(x) == 2
            assert Context().run(module, x) == other(x) == 1
            assert ModelBase.get_experts_implementation(model) == snapshot
            raise RuntimeError("abort")
    assert compiled(x) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture")
@torch.inference_mode()
def test_experts_decode_graph_replay():
    from gptqmodel import EXPERTS
    from gptqmodel.models.ports.runtime.configuration import ConfigBase

    config = ConfigBase(experts_implementation=EXPERTS.GROUPED_MM)
    cls = package.use_experts_implementation(type("CaptureExperts", (_Decorated,), {}))
    experts = cls(config).cuda().eval()
    inputs = tuple(t.cuda() for t in _inputs())
    expected = package.batched_mm_experts_forward(experts, *inputs)
    with package.decode_experts(config):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            experts(*inputs)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = experts(*inputs)
        graph.replay()
        torch.testing.assert_close(captured, expected)
    assert config.experts_plan.backend is EXPERTS.GROUPED_MM


@torch.inference_mode()
def test_batched_mm_releases_up_gather_before_down(monkeypatch):
    import weakref

    experts = _Experts(has_bias=True)
    inputs = _inputs()
    expected = package.batched_mm_experts_forward(experts, *inputs)
    linear = package._batched_linear
    gathered = []

    def track_linear(x, weight, bias, is_transposed):
        gathered.extend((weakref.ref(weight), weakref.ref(bias)))
        return linear(x, weight, bias, is_transposed)

    gate = experts._apply_gate

    def check_gate(x):
        assert len(gathered) == 2
        assert all(ref() is None for ref in gathered)
        return gate(x)

    monkeypatch.setattr(package, "_batched_linear", track_linear)
    monkeypatch.setattr(experts, "_apply_gate", check_gate)
    actual = package.batched_mm_experts_forward(experts, *inputs)
    assert len(gathered) == 4
    assert torch.equal(actual, expected)


def test_capture_follows_bound_expert_kernel_traits():
    def custom(layer, inputs):
        return inputs

    custom.supports_device_routing = True

    class Local(package.ExpertsInterface):
        _global_mapping = {"batched_mm": lambda layer, x: x, "custom": custom}

    assert package.resolve_experts("grouped_mm").capture_safe_decode
    assert package.resolve_experts("custom", Local()).capture_safe_decode
    assert not package.resolve_experts("batched_mm", Local()).capture_safe_decode
    assert not package.resolve_experts("eager").capture_safe_decode
