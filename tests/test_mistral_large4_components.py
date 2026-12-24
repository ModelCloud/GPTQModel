# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Behavioral tests for Mistral Large 4 text components."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from gptqmodel_torch.llama_layers import LlamaRMSNorm


FIXTURE_PATH = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "ports"
    / "mistral_large4"
    / "softmax_scaling_vectors.safetensors"
)
MODULE_NAME = "gptqmodel.models.ports.mistral_large4.modeling_mistral_large4"


class ConfigStub:
    def __init__(self, **fields):
        for name, value in fields.items():
            setattr(self, name, value)


@pytest.fixture(scope="module")
def vectors():
    return load_file(str(FIXTURE_PATH))


@pytest.fixture()
def modeling():
    return importlib.import_module(MODULE_NAME)


def _reference_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    values = x.float()
    normalized = (values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)
    return weight * normalized


def test_softmax_scaling_fixture_cases(modeling, vectors):
    positions = vectors["positions"]
    zero_positions = vectors["zero_positions"]
    cases = (
        ("f32_heads_first_query", "f32_heads_first_expected", True, positions, torch.float32, 1e-5),
        ("f32_seq_first_query", "f32_seq_first_expected", False, positions, torch.float32, 1e-5),
        ("f16_heads_first_query", "f16_heads_first_expected", True, positions, torch.float16, 1e-2),
        ("f16_seq_first_query", "f16_seq_first_expected", False, positions, torch.float16, 1e-2),
        ("f32_heads_first_query", "zero_positions_expected", True, zero_positions, torch.float32, 1e-5),
    )
    for query_key, expected_key, head_dim_first, position_ids, dtype, tolerance in cases:
        module = modeling.MistralLarge4TextSoftmaxScaling(heads=3)
        with torch.no_grad():
            module.scale.copy_(vectors["scale"])
            module.bias.copy_(vectors["bias"])
        query = vectors[query_key].clone()
        before = query.clone()
        expected = vectors[expected_key]
        output = module(query, position_ids, head_dim_first)
        assert output.shape == query.shape
        assert output.dtype == dtype
        assert torch.equal(query, before)
        assert torch.allclose(output, expected, atol=tolerance, rtol=tolerance)


def test_softmax_scaling_properties(modeling, vectors):
    torch.manual_seed(0)
    module = modeling.MistralLarge4TextSoftmaxScaling(heads=3)

    assert set(dict(module.named_parameters()).keys()) == {"scale", "bias"}
    assert dict(module.named_buffers()) == {}
    assert module.scale.shape == (3,)
    assert module.bias.shape == (3,)
    assert module.scale.dtype == torch.get_default_dtype()
    assert module.bias.dtype == torch.get_default_dtype()
    assert module.scale.requires_grad and module.bias.requires_grad
    assert torch.equal(module.scale, torch.zeros(3))
    assert torch.equal(module.bias, torch.ones(3))
    assert sum(parameter.numel() for parameter in module.parameters()) == 6

    with torch.no_grad():
        module.scale.copy_(vectors["scale"])
        module.bias.copy_(vectors["bias"])

    query = vectors["f32_heads_first_query"]
    bias_broadcast = vectors["bias"].view(1, 3, 1, 1)
    zero_output = module(query, vectors["zero_positions"], True)
    assert torch.allclose(zero_output, query * bias_broadcast, atol=1e-5, rtol=1e-5)

    with torch.no_grad():
        module.scale.zero_()
    for head_dim_first, shape in ((True, (2, 3, 4, 5)), (False, (2, 4, 3, 5))):
        positioned = torch.randn(shape)
        output = module(positioned, vectors["positions"], head_dim_first)
        expected_bias = (
            vectors["bias"].view(1, 3, 1, 1) if head_dim_first else vectors["bias"].view(1, 1, 3, 1)
        )
        assert torch.allclose(output, positioned * expected_bias, atol=1e-5, rtol=1e-5)


def test_softmax_scaling_constructor_follows_default_dtype(modeling):
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        module = modeling.MistralLarge4TextSoftmaxScaling(heads=3)
        assert module.scale.dtype == torch.float16
        assert module.bias.dtype == torch.float16
    finally:
        torch.set_default_dtype(previous)


class RecordingAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.calls = []
        self.routes = {"routes": torch.arange(3)}

    def forward(
        self,
        hidden_states,
        *,
        shared_kv_states,
        prev_topk_indices,
        attention_mask,
        position_ids,
        position_embeddings,
        use_cache,
        cache,
        **kwargs,
    ):
        self.calls.append(
            {
                "hidden_states": hidden_states,
                "shared_kv_states": shared_kv_states,
                "prev_topk_indices": prev_topk_indices,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "position_embeddings": position_embeddings,
                "use_cache": use_cache,
                "cache": cache,
                "kwargs": kwargs,
            }
        )
        self.config.call_log.append("attention")
        update = hidden_states * 0.5 + 1.0
        return update, {"attention_weights": True}, self.routes


class RecordingMLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.config = config
        self.intermediate_size = intermediate_size
        self.weight = nn.Parameter(torch.zeros(1))
        self.calls = []

    def forward(self, hidden_states):
        self.calls.append(hidden_states)
        self.config.call_log.append("mlp")
        return hidden_states * 2.0 - 1.0


class RecordingRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(torch.zeros(1))
        self.calls = []

    def forward(self, hidden_states):
        self.calls.append(hidden_states)
        return torch.ones(1), torch.ones(1), torch.ones(1)


class RecordingExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(torch.zeros(1))
        self.calls = []

    def forward(self, tokens, routes, weights):
        self.calls.append((tokens, routes, weights))
        return tokens


def _bind_layer_doubles(monkeypatch, modeling):
    monkeypatch.setattr(modeling, "MistralLarge4TextAttention", RecordingAttention)
    monkeypatch.setattr(modeling, "MistralLarge4TextMLP", RecordingMLP)
    monkeypatch.setattr(modeling, "MistralLarge4TextTopkRouter", RecordingRouter)
    monkeypatch.setattr(modeling, "MistralLarge4TextExperts", RecordingExperts)


@pytest.mark.parametrize("eps", (3e-6, 1e-5))
def test_decoder_layer_dense_structure(modeling, monkeypatch, eps):
    config = ConfigStub(
        hidden_size=8,
        rms_norm_eps=eps,
        mlp_layer_types=["dense"],
        call_log=[],
    )
    _bind_layer_doubles(monkeypatch, modeling)

    layer = modeling.MistralLarge4TextDecoderLayer(config, 0)

    assert isinstance(layer, modeling.GradientCheckpointingLayer)
    assert isinstance(layer.input_layernorm, modeling.MistralLarge4RMSNorm)
    assert isinstance(layer.input_layernorm, LlamaRMSNorm)
    assert isinstance(layer.post_attention_layernorm, modeling.MistralLarge4RMSNorm)
    assert layer.hidden_size == 8
    assert layer.input_layernorm.variance_epsilon == eps
    assert layer.post_attention_layernorm.variance_epsilon == eps
    assert set(dict(layer.named_children()).keys()) == {
        "self_attn",
        "mlp",
        "input_layernorm",
        "post_attention_layernorm",
    }
    assert isinstance(layer.self_attn, RecordingAttention)
    assert layer.self_attn.layer_idx == 0
    assert isinstance(layer.mlp, RecordingMLP)
    assert layer.mlp.intermediate_size is None
    assert "router" not in dict(layer.named_children())
    assert "experts" not in dict(layer.named_children())
    assert "shared_experts" not in dict(layer.named_children())
    assert set(layer.state_dict().keys()) == {
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "mlp.weight",
    }
    assert layer.state_dict()["input_layernorm.weight"].shape == (8,)
    assert layer.state_dict()["post_attention_layernorm.weight"].shape == (8,)


def test_decoder_layer_sparse_structure(modeling, monkeypatch):
    config = ConfigStub(
        hidden_size=8,
        rms_norm_eps=3e-6,
        moe_intermediate_size=4,
        n_shared_experts=2,
        mlp_layer_types=["dense", "sparse"],
        call_log=[],
    )
    _bind_layer_doubles(monkeypatch, modeling)

    layer = modeling.MistralLarge4TextDecoderLayer(config, 1)

    assert isinstance(layer.mlp, modeling.MistralLarge4TextMoE)
    assert isinstance(layer.mlp.router, RecordingRouter)
    assert isinstance(layer.mlp.experts, RecordingExperts)
    assert isinstance(layer.mlp.shared_experts, RecordingMLP)
    assert layer.mlp.shared_experts.intermediate_size == 8
    assert "gate" not in dict(layer.mlp.named_children())
    assert set(layer.state_dict().keys()) == {
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "mlp.router.weight",
        "mlp.experts.weight",
        "mlp.shared_experts.weight",
    }


def test_decoder_layer_released_dimensions(modeling, monkeypatch):
    config = ConfigStub(
        hidden_size=6144,
        rms_norm_eps=1e-5,
        mlp_layer_types=["dense"],
        call_log=[],
    )
    _bind_layer_doubles(monkeypatch, modeling)

    layer = modeling.MistralLarge4TextDecoderLayer(config, 0)

    assert layer.hidden_size == 6144
    assert layer.input_layernorm.variance_epsilon == 1e-5
    assert layer.post_attention_layernorm.variance_epsilon == 1e-5
    assert layer.input_layernorm.weight.shape == (6144,)
    assert layer.post_attention_layernorm.weight.shape == (6144,)


def test_decoder_layer_forward_order_and_residuals(modeling, monkeypatch):
    config = ConfigStub(
        hidden_size=6,
        rms_norm_eps=3e-6,
        mlp_layer_types=["dense"],
        call_log=[],
    )
    monkeypatch.setattr(modeling, "MistralLarge4TextAttention", RecordingAttention)
    monkeypatch.setattr(modeling, "MistralLarge4TextMLP", RecordingMLP)

    layer = modeling.MistralLarge4TextDecoderLayer(config, 0)
    input_weight = torch.linspace(0.5, 1.5, 6)
    post_weight = torch.linspace(1.0, 2.0, 6)
    with torch.no_grad():
        layer.input_layernorm.weight.copy_(input_weight)
        layer.post_attention_layernorm.weight.copy_(post_weight)

    hidden_states = torch.randn(2, 3, 6)
    shared_kv = {"kv": torch.randn(2)}
    attention_mask = torch.zeros(2, 3)
    position_ids = torch.arange(3).expand(2, 3)
    cache = object()
    position_embeddings = (torch.randn(3, 2), torch.randn(3, 2))
    prev_topk_indices = torch.tensor([[1, 2], [3, 4]])
    extra_kwarg = object()

    output, routes = layer(
        hidden_states,
        shared_kv,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        use_cache=True,
        position_embeddings=position_embeddings,
        prev_topk_indices=prev_topk_indices,
        extra=extra_kwarg,
    )

    attention_call = layer.self_attn.calls[0]
    normalized_input = _reference_rms_norm(hidden_states, input_weight, config.rms_norm_eps)
    assert torch.allclose(attention_call["hidden_states"], normalized_input)
    assert attention_call["shared_kv_states"] is shared_kv
    assert attention_call["attention_mask"] is attention_mask
    assert attention_call["position_ids"] is position_ids
    assert attention_call["cache"] is cache
    assert attention_call["use_cache"] is True
    assert attention_call["position_embeddings"] is position_embeddings
    assert attention_call["prev_topk_indices"] is prev_topk_indices
    assert attention_call["kwargs"] == {"extra": extra_kwarg}
    assert config.call_log == ["attention", "mlp"]
    assert routes is layer.self_attn.routes

    update = normalized_input * 0.5 + 1.0
    stream = hidden_states + update
    mlp_input = _reference_rms_norm(stream, post_weight, config.rms_norm_eps)
    assert len(layer.mlp.calls) == 1
    assert torch.allclose(layer.mlp.calls[0], mlp_input)
    expected = stream + (mlp_input * 2.0 - 1.0)
    assert torch.allclose(output, expected)


class MoERouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(torch.zeros(1))
        self.calls = []

    def forward(self, hidden_states):
        self.calls.append(hidden_states)
        token_count = hidden_states.numel() // hidden_states.shape[-1]
        logits = torch.zeros(token_count, 2)
        weights = torch.linspace(0.1, 0.9, token_count)
        routes = torch.arange(token_count)
        return logits, weights, routes


class MoEExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(torch.ones(1))
        self.calls = []

    def forward(self, tokens, routes, weights):
        self.calls.append((tokens, routes, weights))
        return tokens.float() + weights.unsqueeze(-1) + routes.unsqueeze(-1).to(torch.float32)


class MoEShared(nn.Module):
    instances = []

    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.config = config
        self.intermediate_size = intermediate_size
        self.calls = []
        MoEShared.instances.append(self)

    def forward(self, hidden_states):
        self.calls.append(hidden_states)
        return hidden_states.float() * 0.25 + 1.0


def _bind_moe_doubles(monkeypatch, modeling):
    monkeypatch.setattr(modeling, "MistralLarge4TextTopkRouter", MoERouter)
    monkeypatch.setattr(modeling, "MistralLarge4TextExperts", MoEExperts)
    monkeypatch.setattr(modeling, "MistralLarge4TextMLP", MoEShared)


def test_moe_structure_and_forward(modeling, monkeypatch):
    MoEShared.instances.clear()
    config = ConfigStub(moe_intermediate_size=7, n_shared_experts=3)
    _bind_moe_doubles(monkeypatch, modeling)

    moe = modeling.MistralLarge4TextMoE(config)
    assert moe.config is config
    assert set(dict(moe.named_children()).keys()) == {"router", "experts", "shared_experts"}
    assert "gate" not in dict(moe.named_children())
    assert not hasattr(moe, "gate")
    assert set(moe.state_dict().keys()) == {
        "router.weight",
        "experts.weight",
        "shared_experts.weight",
    }
    shared_experts = moe.shared_experts
    assert shared_experts.intermediate_size == 21
    assert shared_experts.config is config

    hidden_states = torch.randn(2, 3, 5)
    output = moe(hidden_states)

    assert len(moe.router.calls) == 1
    assert moe.router.calls[0] is hidden_states
    assert len(moe.experts.calls) == 1
    tokens, routes, weights = moe.experts.calls[0]
    assert tokens.shape == (6, 5)
    assert torch.equal(tokens, hidden_states.reshape(-1, 5))
    assert torch.equal(routes, torch.arange(6))
    assert torch.equal(weights, torch.linspace(0.1, 0.9, 6))
    assert len(shared_experts.calls) == 1
    assert shared_experts.calls[0] is hidden_states

    mixture = (
        tokens.float()
        + weights.unsqueeze(-1)
        + routes.unsqueeze(-1).to(torch.float32)
    ).reshape(hidden_states.shape)
    shared = hidden_states.float() * 0.25 + 1.0
    expected = mixture + shared
    assert output.shape == hidden_states.shape
    assert output.dtype == hidden_states.dtype
    assert torch.allclose(output, expected)


def test_moe_shared_expert_released_width(modeling, monkeypatch):
    MoEShared.instances.clear()
    config = ConfigStub(moe_intermediate_size=6144, n_shared_experts=1)
    _bind_moe_doubles(monkeypatch, modeling)

    moe = modeling.MistralLarge4TextMoE(config)
    assert moe.shared_experts.intermediate_size == 6144
    assert moe.shared_experts.config is config


def test_moe_forward_casts_to_activation_dtype(modeling, monkeypatch):
    MoEShared.instances.clear()
    config = ConfigStub(moe_intermediate_size=7, n_shared_experts=3)
    _bind_moe_doubles(monkeypatch, modeling)

    moe = modeling.MistralLarge4TextMoE(config)
    hidden_states = torch.randn(2, 3, 5).to(torch.float16)
    output = moe(hidden_states)

    tokens, routes, weights = moe.experts.calls[0]
    mixture = (
        tokens.float()
        + weights.unsqueeze(-1)
        + routes.unsqueeze(-1).to(torch.float32)
    ).reshape(hidden_states.shape)
    shared = hidden_states.float() * 0.25 + 1.0
    expected = (mixture + shared).to(torch.float16)
    assert output.dtype == torch.float16
    assert output.shape == hidden_states.shape
    assert torch.allclose(output, expected)


def test_production_module_has_no_transformers_imports(modeling):
    source = Path(modeling.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("transformers")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("transformers")
