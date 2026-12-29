# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models import auto
from gptqmodel.models.definitions.flint import FlintQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.utils.model import find_modules


def test_flint_model_definition_is_registered(tmp_path):
    from gptqmodel.models.ports.native.auto import CONFIG_MAPPING

    CONFIG_MAPPING["flint"]().save(tmp_path)
    assert auto.check_and_get_model_definition(str(tmp_path)) is FlintQModel


def test_flint_model_tree_covers_experts_and_attention_sinks():
    layer = FlintQModel.module_tree[3]
    assert "softmax_offset:!" in layer["self_attn"]
    assert "experts" in layer["mlp:moe"]
    assert "shared_expert" in layer["mlp:moe"]


def test_flint_defuser_splits_stacked_experts_and_preserves_forward():
    modeling_flint = pytest.importorskip("transformers.models.flint.modeling_flint")
    config = modeling_flint.FlintConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=24,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        mlp_only_layers=[0],
        max_position_embeddings=32,
    )
    model = modeling_flint.FlintForCausalLM(config).eval()
    experts = model.model.layers[1].mlp.experts
    hidden_states = torch.randn(5, config.hidden_size)
    top_k_indices = torch.tensor([[0, 1], [2, 3], [1, 2], [3, 0], [2, 1]])
    top_k_weights = torch.full((5, 2), 0.5)

    with torch.no_grad():
        expected = experts(hidden_states, top_k_indices, top_k_weights)

    assert _convert_model_with_defuser(FlintQModel, model, cleanup_original=False)

    with torch.no_grad():
        actual = experts(hidden_states, top_k_indices, top_k_weights)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    modules = find_modules(model)
    assert "model.layers.1.mlp.experts.0.gate" in modules
    assert "model.layers.1.mlp.experts.0.up" in modules
    assert "model.layers.1.mlp.experts.0.down" in modules


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_flint_rms_norm_matches_reference_dtype_rounding(dtype):
    reference_modeling = pytest.importorskip("transformers.models.flint.modeling_flint")
    from gptqmodel.models.ports.native.flint.modeling_flint import FlintRMSNorm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    expected_norm = reference_modeling.FlintRMSNorm(16).to(device=device, dtype=dtype)
    actual_norm = FlintRMSNorm(16).to(device=device, dtype=dtype)
    weight = torch.randn(16, device=device, dtype=dtype)
    expected_norm.weight.data.copy_(weight)
    actual_norm.weight.data.copy_(weight)
    inputs = torch.randn(4, 16, device=device, dtype=dtype)

    with torch.no_grad():
        expected = expected_norm(inputs)
        actual = actual_norm(inputs)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast required")
def test_flint_router_matches_reference_under_autocast():
    from transformers import FlintConfig as ReferenceConfig
    from transformers.models.flint.modeling_flint import FlintTopKRouter as ReferenceRouter

    from gptqmodel.models.ports.native.flint.configuration_flint import FlintConfig
    from gptqmodel.models.ports.native.flint.modeling_flint import FlintTopKRouter

    config = {
        "vocab_size": 64,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 64,
        "attn_implementation": "eager",
    }
    expected_router = ReferenceRouter(ReferenceConfig(**config)).cuda()
    actual_router = FlintTopKRouter(FlintConfig(**config)).cuda()
    torch.manual_seed(0)
    weight = torch.randn(expected_router.weight.shape, device="cuda") * 0.5
    expected_router.weight.data.copy_(weight)
    actual_router.weight.data.copy_(weight)
    inputs = torch.randn(4, 16, 8, device="cuda") * 2

    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        expected_logits, expected_weights, expected_indices = expected_router(inputs)
        actual_logits, actual_weights, actual_indices = actual_router(inputs)

    assert actual_logits.dtype == torch.float32
    torch.testing.assert_close(actual_logits, expected_logits, atol=0, rtol=0)
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)
    assert torch.equal(actual_indices, expected_indices)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast required")
def test_flint_attention_matches_reference_under_autocast():
    from transformers import FlintConfig as ReferenceConfig
    from transformers.models.flint.modeling_flint import FlintAttention as ReferenceAttention
    from transformers.models.flint.modeling_flint import (
        FlintRotaryEmbedding as ReferenceRotaryEmbedding,
    )

    from gptqmodel.models.ports.native.flint.configuration_flint import FlintConfig
    from gptqmodel.models.ports.native.flint.modeling_flint import (
        FlintAttention,
    )

    config = {
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 24,
        "moe_intermediate_size": 8,
        "shared_expert_intermediate_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 64,
        "attention_dropout": 0.0,
        "attention_bias": False,
        "layer_types": ["sliding_attention", "full_attention"],
        "attn_implementation": "eager",
    }
    reference_config = ReferenceConfig(**config)
    local_config = FlintConfig(**config)
    expected_attention = ReferenceAttention(reference_config, 0).eval().cuda()
    actual_attention = FlintAttention(local_config, 0).eval().cuda()
    torch.manual_seed(0)
    with torch.no_grad():
        for name, parameter in expected_attention.named_parameters():
            parts = name.split(".")
            local_name = {
                "q_proj": "q",
                "k_proj": "k",
                "v_proj": "v",
                "o_proj": "out",
            }.get(parts[0], parts[0])
            local_parameter = actual_attention.get_parameter(
                ".".join([local_name, *parts[1:]]) if len(parts) > 1 else local_name
            )
            value = torch.randn(parameter.shape, device="cuda", dtype=parameter.dtype) * 0.3
            parameter.copy_(value)
            local_parameter.copy_(value)

    inputs = torch.randn(2, 7, 16, device="cuda")
    position_ids = torch.arange(7, device="cuda").unsqueeze(0).expand(2, -1)
    cos, sin = ReferenceRotaryEmbedding(reference_config).cuda()(inputs, position_ids)
    mask = torch.zeros(7, 7, device="cuda").masked_fill(
        torch.triu(torch.ones(7, 7, device="cuda", dtype=torch.bool), 1), float("-inf")
    ).view(1, 1, 7, 7)

    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        expected_output, expected_weights = expected_attention(inputs, (cos, sin), mask)
        actual_output, actual_weights = actual_attention(inputs, (cos, sin), mask)

    assert actual_weights.dtype == expected_weights.dtype
    torch.testing.assert_close(actual_output, expected_output, atol=0, rtol=0)
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)
