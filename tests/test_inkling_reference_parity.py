# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch


def _config_options():
    return {
        "hidden_size": 32,
        "intermediate_size": 64,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 2,
        "vocab_size": 64,
        "unpadded_vocab_size": 63,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "swa_num_attention_heads": 2,
        "swa_num_key_value_heads": 2,
        "swa_head_dim": 8,
        "layer_types": ["hybrid_sliding", "hybrid"],
        "mlp_layer_types": ["dense", "sparse"],
        "sliding_window_size": 4,
        "d_rel": 8,
        "rel_extent": 8,
        "hidden_act": "gelu",
        "n_routed_experts": 4,
        "n_shared_experts": 2,
        "num_experts_per_tok": 2,
        "log_scaling_n_floor": 5,
        "conv_kernel_size": 3,
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_log_scaling_matches_reference(dtype):
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.inkling.configuration_inkling import (
        InklingTextConfig as ReferenceConfig,
    )
    from transformers.models.inkling.modeling_inkling import (
        InklingAttention as ReferenceAttention,
    )

    from gptqmodel.models.ports.native.inkling.configuration_inkling import (
        InklingTextConfig as LocalConfig,
    )
    from gptqmodel.models.ports.native.inkling.modeling_inkling import (
        InklingAttention as LocalAttention,
    )

    options = _config_options()
    reference_config = ReferenceConfig(**options)
    reference_config._attn_implementation = "eager"
    local_config = LocalConfig(**options)
    local_config._attn_implementation = "eager"

    torch.manual_seed(7)
    local_source = LocalAttention(local_config, 1).eval()
    with torch.no_grad():
        for name, parameter in local_source.named_parameters():
            if "norm" in name:
                parameter.fill_(1.0)
            else:
                parameter.normal_(std=0.1)
    state = {
        {
            "q.weight": "q_proj.weight",
            "k.weight": "k_proj.weight",
            "v.weight": "v_proj.weight",
            "out.weight": "o_proj.weight",
        }.get(name, name): value
        for name, value in local_source.state_dict().items()
    }

    reference = ReferenceAttention(reference_config, 1).to(dtype).eval()
    local = LocalAttention(local_config, 1).to(dtype).eval()
    reference.load_state_dict({name: value.to(dtype) for name, value in state.items()})
    local.load_state_dict(
        {name: value.to(dtype) for name, value in local_source.state_dict().items()}
    )

    torch.manual_seed(123)
    hidden_states = torch.randn(2, 129, 32, dtype=dtype)
    causal = torch.tril(torch.ones(129, 129, dtype=torch.bool))
    attention_mask = torch.zeros(1, 1, 129, 129, dtype=dtype)
    attention_mask.masked_fill_(~causal, torch.finfo(dtype).min)

    with torch.no_grad():
        expected_output, expected_weights = reference(hidden_states, attention_mask)
        actual_output, actual_weights = local(hidden_states, attention_mask)

    torch.testing.assert_close(
        actual_output, expected_output, rtol=5e-5, atol=5e-5
    )
    torch.testing.assert_close(
        actual_weights, expected_weights, rtol=5e-5, atol=5e-5
    )
