# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Lara Mini norms and full-model parity against the reference implementation."""

import pytest
import torch

from gptqmodel.models.ports.lara_mini import (
    LaraMiniConfig,
    LaraMiniForCausalLM,
    LaraMiniRMSNorm,
    LaraMiniRMSNormGated,
)
from gptqmodel_torch.lara_mini import _LaraGatedNorm


DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _reference():
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.lara_mini.configuration_lara_mini import LaraMiniConfig as ReferenceConfig
    from transformers.models.lara_mini.modeling_lara_mini import (
        LaraMiniForCausalLM as ReferenceModel,
    )
    from transformers.models.lara_mini.modeling_lara_mini import (
        LaraMiniRMSNorm as ReferenceRMSNorm,
    )
    from transformers.models.lara_mini.modeling_lara_mini import (
        LaraMiniRMSNormGated as ReferenceRMSNormGated,
    )

    return ReferenceConfig, ReferenceModel, ReferenceRMSNorm, ReferenceRMSNormGated


@pytest.mark.parametrize("dtype", DTYPES)
def test_norms_match_reference(dtype):
    _, _, ReferenceRMSNorm, ReferenceRMSNormGated = _reference()
    torch.manual_seed(5)
    hidden = (torch.randn(2, 7, 16) * 2).to(dtype)
    gate = torch.randn(2, 7, 16).to(dtype)

    reference_norm = ReferenceRMSNorm(16, 1e-6).to(dtype)
    local_norm = LaraMiniRMSNorm(16, 1e-6).to(dtype)
    reference_gated = ReferenceRMSNormGated(16, 1e-6).to(dtype)
    local_gated = LaraMiniRMSNormGated(16, 1e-6).to(dtype)
    standalone_gated = _LaraGatedNorm(16, 1e-6).to(dtype)

    with torch.no_grad():
        for module in (reference_norm, local_norm, reference_gated, local_gated, standalone_gated):
            module.weight.normal_(1, 0.2)
        local_norm.weight.copy_(reference_norm.weight)
        local_gated.weight.copy_(reference_gated.weight)
        standalone_gated.weight.copy_(reference_gated.weight)

        expected_norm = reference_norm(hidden)
        expected_gated = reference_gated(hidden, gate)
        torch.testing.assert_close(local_norm(hidden), expected_norm, atol=0, rtol=0)
        torch.testing.assert_close(local_gated(hidden, gate), expected_gated, atol=0, rtol=0)
        torch.testing.assert_close(standalone_gated(hidden, gate), expected_gated, atol=0, rtol=0)


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_full_model_matches_reference(dtype, attn):
    ReferenceConfig, ReferenceModel, _, _ = _reference()
    config = {
        "vocab_size": 64,
        "hidden_size": 16,
        "num_hidden_layers": 5,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_conv_kernel_dim": 4,
        "moe_intermediate_size": 8,
        "shared_expert_intermediate_size": 8,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
        "sliding_window": 4,
        "max_position_embeddings": 32,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "hidden_act": "silu",
        "pad_token_id": 0,
        "attn_implementation": attn,
    }
    torch.manual_seed(7)
    local = LaraMiniForCausalLM(LaraMiniConfig(**config)).to(dtype).eval()
    reference = ReferenceModel(ReferenceConfig(**config)).to(dtype).eval()
    with torch.no_grad():
        for parameter in local.parameters():
            parameter.normal_(0, 0.1)
        local_state = local.state_dict()
        mapping = {
            "model.embed_tokens.weight": local_state["model.token_embedding.weight"],
            "model.norm.weight": local_state["model.norm.weight"],
            "lm_head.weight": local_state["lm_head.weight"],
        }
        for layer in range(5):
            local_prefix = f"model.layers.{layer}."
            reference_prefix = f"model.layers.{layer}."
            mapping[reference_prefix + "input_layernorm.weight"] = local_state[local_prefix + "input_layernorm.weight"]
            mapping[reference_prefix + "post_attention_layernorm.weight"] = local_state[
                local_prefix + "post_attn_layernorm.weight"
            ]
            mapping[reference_prefix + "mlp.gate.weight"] = local_state[local_prefix + "mlp.router.weight"]
            mapping[reference_prefix + "mlp.experts.gate_up_proj"] = local_state[
                local_prefix + "mlp.experts.gate_up_proj"
            ]
            mapping[reference_prefix + "mlp.experts.down_proj"] = local_state[local_prefix + "mlp.experts.down"]
            for source, target in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
                mapping[reference_prefix + f"mlp.shared_expert.{target}.weight"] = local_state[
                    local_prefix + f"mlp.shared_expert.{source}.weight"
                ]
            if local.config.layer_types[layer] == "linear_attention":
                names = (
                    "dt_bias",
                    "A_log",
                    "conv1d.weight",
                    "norm.weight",
                    "out_proj.weight",
                    "in_proj_qkv.weight",
                    "in_proj_z.weight",
                    "in_proj_b.weight",
                    "in_proj_a.weight",
                )
                for name in names:
                    mapping[reference_prefix + f"linear_attn.{name}"] = local_state[
                        local_prefix + f"linear_attn.{name}"
                    ]
            else:
                for source, target in (
                    ("q", "q_proj"),
                    ("k", "k_proj"),
                    ("v", "v_proj"),
                    ("out", "o_proj"),
                    ("q_norm", "q_norm"),
                    ("k_norm", "k_norm"),
                ):
                    mapping[reference_prefix + f"self_attn.{target}.weight"] = local_state[
                        local_prefix + f"self_attn.{source}.weight"
                    ]
        missing, unexpected = reference.load_state_dict(mapping, strict=False)
        assert not missing and not unexpected, (missing, unexpected)

    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    with torch.inference_mode():
        local_logits = local(input_ids=input_ids).logits
        reference_logits = reference(input_ids=input_ids).logits
    torch.testing.assert_close(local_logits, reference_logits, atol=1e-6, rtol=0)
