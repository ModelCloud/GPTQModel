# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


def _router_kwargs(hidden_size):
    return {
        "hidden_size": hidden_size,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_group": 2,
        "topk_group": 1,
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "num_hidden_layers": 1,
        "mlp_layer_types": ["sparse"],
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast required")
def test_native_router_matches_reference_under_autocast():
    from transformers.models.minicpm5_moe.configuration_minicpm5_moe import (
        MiniCPM5MoeConfig as ReferenceConfig,
    )
    from transformers.models.minicpm5_moe.modeling_minicpm5_moe import (
        MiniCPM5MoeTopkRouter as ReferenceRouter,
    )

    from gptqmodel.models.ports.minicpm5_moe import MiniCPM5MoeConfig, MiniCPM5MoeModel

    expected_router = ReferenceRouter(ReferenceConfig(**_router_kwargs(8))).cuda()
    model = MiniCPM5MoeModel(
        MiniCPM5MoeConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_group=2,
            topk_group=1,
            moe_intermediate_size=8,
            mlp_layer_types=["sparse"],
            norm_topk_prob=True,
            routed_scaling_factor=2.5,
        )
    )
    actual_router = model.layers[0].mlp.router.cuda()

    torch.manual_seed(0)
    weight = torch.randn(4, 8, device="cuda") * 0.5
    bias = torch.tensor([0.1, -0.2, 0.0, 0.05], device="cuda")
    expected_router.weight.data.copy_(weight)
    actual_router.weight.data.copy_(weight)
    expected_router.e_score_correction_bias.data.copy_(bias)
    actual_router.e_score_correction_bias.data.copy_(bias)
    inputs = (torch.randn(16, 8, device="cuda") * 2).to(torch.bfloat16)

    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        expected_logits, expected_weights, expected_indices = expected_router(inputs)
        actual_logits, actual_weights, actual_indices = actual_router(inputs)

    assert actual_logits.dtype == torch.float32
    torch.testing.assert_close(actual_logits, expected_logits, atol=0, rtol=0)
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)
    assert torch.equal(actual_indices, expected_indices)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast required")
def test_standalone_router_matches_reference_under_autocast():
    from transformers.models.minicpm5_moe.configuration_minicpm5_moe import (
        MiniCPM5MoeConfig as ReferenceConfig,
    )
    from transformers.models.minicpm5_moe.modeling_minicpm5_moe import (
        MiniCPM5MoeTopkRouter as ReferenceRouter,
    )

    from gptqmodel_torch.minicpm5_moe import StandaloneMiniCPM5MoE

    expected_router = ReferenceRouter(ReferenceConfig(**_router_kwargs(16))).cuda()
    config = {
        "model_type": "minicpm5_moe",
        "hidden_size": 16,
        "layers_hidden": 2,
        "attention_heads": 4,
        "key_value_heads": 2,
        "head_dim": 8,
        "intermediate_size": 16,
        "moe_intermediate_size": 8,
        "experts_per_token": 2,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "n_group": 2,
        "topk_group": 1,
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "first_k_dense_replace": 1,
        "vocab": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 64,
        "tie_word_embeddings": False,
        "use_gated_attention": True,
        "mlp_layer_types": ["dense", "sparse"],
        "quantization_config": {
            "quant_method": "awq",
            "bits": 4,
            "sym": False,
            "zero_point": True,
            "group_size": 8,
        },
    }
    model = StandaloneMiniCPM5MoE(config)
    experts = model.model.layers[1].mlp
    experts.router.cuda()

    torch.manual_seed(0)
    weight = torch.randn(4, 16, device="cuda") * 0.5
    bias = torch.tensor([0.1, -0.2, 0.0, 0.05], device="cuda")
    expected_router.weight.data.copy_(weight)
    experts.router.weight.data.copy_(weight)
    expected_router.e_score_correction_bias.data.copy_(bias)
    experts.router.e_score_correction_bias.data.copy_(bias)
    inputs = (torch.randn(16, 16, device="cuda") * 2).to(torch.bfloat16)

    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        expected_logits, expected_weights, expected_indices = expected_router(inputs)
        actual_logits = experts.router_logits(inputs)
        actual_weights, actual_indices = experts.route(actual_logits)

    assert actual_logits.dtype == torch.float32
    torch.testing.assert_close(actual_logits, expected_logits, atol=0, rtol=0)
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)
    assert torch.equal(actual_indices, expected_indices)
