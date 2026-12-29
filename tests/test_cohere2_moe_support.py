# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models import auto
from gptqmodel.models.definitions.cohere2_moe import Cohere2MoeQModel
from gptqmodel.models.ports.native.auto import CONFIG_MAPPING


def test_cohere2_moe_model_type_selects_definition(tmp_path):
    CONFIG_MAPPING["cohere2_moe"]().save(tmp_path)

    assert auto.check_and_get_model_definition(str(tmp_path)) is Cohere2MoeQModel


def test_cohere2_moe_module_tree_expands_dense_and_sparse_moe_paths():
    layer_modules = Cohere2MoeQModel.simple_layer_modules(
        model_config=SimpleNamespace(num_experts=3),
        quantize_config=SimpleNamespace(dynamic=None),
    )
    flat_modules = {name for block in layer_modules for name in block}

    assert Cohere2MoeQModel.layer_modules_strict is False
    assert "self_attn.q" in flat_modules
    assert "self_attn.k" in flat_modules
    assert "self_attn.v" in flat_modules
    assert "self_attn.out" in flat_modules
    assert "post_attn_layernorm" not in flat_modules
    assert "mlp.gate" in flat_modules
    assert "mlp.up" in flat_modules
    assert "mlp.down" in flat_modules
    assert "mlp.experts.0.gate" in flat_modules
    assert "mlp.experts.1.up" in flat_modules
    assert "mlp.experts.2.down" in flat_modules
    assert "mlp.router" not in flat_modules


def test_cohere2_moe_consumes_defuser_for_fused_expert_conversion():
    modeling_cohere2_moe = pytest.importorskip("transformers.models.cohere2_moe.modeling_cohere2_moe")

    from gptqmodel_torch.defusing import convert_model
    from gptqmodel_torch.defusing.model_registry import MODEL_CONFIG

    assert "cohere2_moe" in MODEL_CONFIG

    config = modeling_cohere2_moe.Cohere2MoeConfig(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=8,
        prefix_dense_intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        num_experts=3,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
    )
    model = modeling_cohere2_moe.Cohere2MoeForCausalLM(config)
    experts = model.model.layers[1].mlp.experts
    assert hasattr(experts, "gate_up_proj")

    assert convert_model(model, cleanup_original=False) is True
    experts = model.model.layers[1].mlp.experts
    assert not hasattr(experts, "gate_up_proj")
    assert hasattr(experts, "0")
    assert hasattr(experts[0], "gate")
    assert hasattr(experts[0], "up")
    assert hasattr(experts[0], "down")


def test_cohere2_moe_folds_legacy_rope_scaling_at_parse_time():
    """A released ``rope_scaling`` must become the canonical ``rope_parameters``."""

    import torch

    from gptqmodel.models.ports.native.cohere2_moe.configuration_cohere2_moe import Cohere2MoeConfig
    from gptqmodel.models.ports.rotary import RotaryEmbedding

    settings = {"head_dim": 8, "max_position_embeddings": 16}
    rope = {
        "rope_type": "yarn",
        "rope_theta": 10000.0,
        "factor": 2.0,
        "original_max_position_embeddings": 8,
        "attention_factor": 1.5,
    }
    legacy = Cohere2MoeConfig(rope_scaling=dict(rope), **settings)
    canonical = Cohere2MoeConfig(rope_parameters=dict(rope), **settings)

    assert legacy.rope_parameters == canonical.rope_parameters

    legacy_rotary = RotaryEmbedding(legacy)
    canonical_rotary = RotaryEmbedding(canonical)
    torch.testing.assert_close(legacy_rotary.inv_freq, canonical_rotary.inv_freq)
    assert legacy_rotary.attention_scaling == canonical_rotary.attention_scaling == 1.5


@pytest.mark.parametrize("prefix_pattern", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cohere2_moe_dense_full_attention_matches_reference_rope(prefix_pattern, dtype):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.cohere2_moe.modeling_cohere2_moe import (
        Cohere2MoeAttention as ReferenceCohere2MoeAttention,
    )

    from gptqmodel.models.ports.native.cohere2_moe.configuration_cohere2_moe import Cohere2MoeConfig
    from gptqmodel.models.ports.native.cohere2_moe.modeling_cohere2_moe import Cohere2MoeAttention

    options = {
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "num_experts": 3,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 64,
        "first_k_dense_replace": 2,
        "prefix_dense_sliding_window_pattern": prefix_pattern,
        "sliding_window": 4,
        "sliding_window_pattern": 4,
        "prefix_dense_intermediate_size": 16,
        "eos_token_id": 2,
        "bos_token_id": 1,
        "pad_token_id": 0,
        "attn_implementation": "eager",
    }
    reference = ReferenceCohere2MoeAttention(transformers.Cohere2MoeConfig(**options), 1).to(dtype).eval()
    candidate = Cohere2MoeAttention(Cohere2MoeConfig(**options), 1).to(dtype).eval()

    assert candidate.sliding_window is None
    assert candidate.force_rope == (prefix_pattern == 1)
    assert reference.force_rope == candidate.force_rope
    for local_name, reference_name in (
        ("q", "q_proj"),
        ("k", "k_proj"),
        ("v", "v_proj"),
        ("out", "o_proj"),
    ):
        local = getattr(candidate, local_name)
        expected = getattr(reference, reference_name)
        local.weight.data.copy_(expected.weight.data)
        if expected.bias is not None:
            local.bias.data.copy_(expected.bias.data)

    hidden = torch.randn(2, 5, 16, generator=torch.Generator().manual_seed(3)).to(dtype)
    cos = torch.randn(1, 5, 8, generator=torch.Generator().manual_seed(4)).to(dtype)
    sin = torch.randn(1, 5, 8, generator=torch.Generator().manual_seed(5)).to(dtype)
    with torch.no_grad():
        expected_output, expected_weights = reference(hidden, (cos, sin), attention_mask=None)
        actual_output, actual_weights = candidate(hidden, (cos, sin), attention_mask=None)

    torch.testing.assert_close(actual_output, expected_output, atol=0, rtol=0)
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)


@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cohere2_moe_sigmoid_router_selects_raw_logits(top_k, dtype):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.cohere2_moe.modeling_cohere2_moe import (
        Cohere2MoeTopKRouter as ReferenceCohere2MoeTopKRouter,
    )

    from gptqmodel.models.ports.native.cohere2_moe.configuration_cohere2_moe import Cohere2MoeConfig
    from gptqmodel.models.ports.native.cohere2_moe.modeling_cohere2_moe import Cohere2MoeTopKRouter

    options = {
        "vocab_size": 64,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "num_experts": 4,
        "num_experts_per_tok": top_k,
        "max_position_embeddings": 64,
        "expert_selection_fn": "sigmoid",
        "norm_topk_prob": True,
        "eos_token_id": 2,
        "bos_token_id": 1,
        "pad_token_id": 0,
    }
    reference = ReferenceCohere2MoeTopKRouter(transformers.Cohere2MoeConfig(**options)).to(dtype).eval()
    candidate = Cohere2MoeTopKRouter(Cohere2MoeConfig(**options)).to(dtype).eval()
    with torch.no_grad():
        for row, value in enumerate((0.0, 20.0, 30.0, 100.0)):
            reference.weight[row].zero_()
            candidate.weight[row].zero_()
            reference.weight[row, 0] = value
            candidate.weight[row, 0] = value

    hidden = torch.zeros(1, 8, dtype=dtype)
    hidden[0, 0] = 1
    with torch.no_grad():
        expected_logits, expected_weights, expected_indices = reference(hidden)
        actual_logits, actual_weights, actual_indices = candidate(hidden)

    torch.testing.assert_close(actual_logits, expected_logits, atol=0, rtol=0)
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)
    assert torch.equal(actual_indices, expected_indices)
