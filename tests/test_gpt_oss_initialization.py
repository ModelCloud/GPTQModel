# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-OSS initialization parity with Transformers."""

import pytest
import torch


@torch.inference_mode()
def test_gpt_oss_router_bias_matches_reference_initialization():
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from gptqmodel.models.ports.native.gpt_oss.configuration_gpt_oss import GptOssConfig
    from gptqmodel.models.ports.native.gpt_oss.modeling_gpt_oss import GptOssForCausalLM

    options = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 64,
        "layer_types": ["sliding_attention"],
        "sliding_window": 8,
        "attention_bias": True,
        "attention_dropout": 0.0,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 16,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "initializer_range": 0.2,
    }
    torch.manual_seed(7)
    local = GptOssForCausalLM(GptOssConfig(**options)).eval()
    torch.manual_seed(7)
    reference = transformers.GptOssForCausalLM(
        transformers.GptOssConfig(**options)
    ).eval()

    local_bias = local.model.layers[0].mlp.router.bias
    reference_bias = reference.model.layers[0].mlp.router.bias
    assert local_bias.abs().max() > 0
    torch.testing.assert_close(local_bias, reference_bias, atol=0, rtol=0)
