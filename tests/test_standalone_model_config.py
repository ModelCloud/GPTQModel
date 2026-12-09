# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel_torch.lfm2 import StandaloneLfm2
from gptqmodel_torch.model_config import telechat_config


def test_lfm2_legacy_config_reconstructs_same_layers_and_logits():
    legacy = {
        "model_type": "lfm2", "vocab_size": 32, "hidden_size": 16, "num_attention_heads": 2,
        "num_key_value_heads": 1, "num_hidden_layers": 2, "block_ff_dim": 48,
        "block_multiple_of": 8, "full_attn_idxs": [1], "norm_eps": 0.003, "tie_embedding": True,
    }

    class DenseLfm2(StandaloneLfm2):
        dense_projections = True

    first = DenseLfm2(legacy)
    second = DenseLfm2(first.config)
    assert "intermediate_size" not in legacy
    assert first.config == second.config
    assert second.config["intermediate_size"] == 32
    assert second.config["layer_types"] == ["conv", "full_attention"]
    assert second.config["rms_norm_eps"] == 0.003
    second.load_state_dict(first.state_dict(), strict=True)
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        torch.testing.assert_close(first(ids).logits, second(ids).logits, rtol=0, atol=0)


def test_telechat_legacy_policy_survives_materialized_default_theta():
    legacy = {
        "model_type": "telechat", "n_embed": 64, "n_layer": 2, "n_head": 4,
        "torch_dtype": "bfloat16", "vocab_size": 96, "ffn_hidden_size": 96,
    }
    cfg = telechat_config(legacy)
    assert cfg["telechat_rope_precision"] == "float16"
    assert cfg["telechat_rope_policy"] == "legacy"
    assert cfg == telechat_config(cfg)
    modern = telechat_config({**legacy, "rope_theta": 1e6})
    assert modern["telechat_rope_precision"] == "bfloat16"
    assert modern["telechat_rope_policy"] == "modern"


def test_phimoe_legacy_longrope_round_trip():
    from gptqmodel_torch.phi_config import phimoe_config

    scaling = {
        "type": "longrope", "original_max_position_embeddings": 8,
        "short_mscale": 0.8, "long_mscale": 1.2, "short_factor": [1.0, 1.0], "long_factor": [2.0, 2.0],
    }
    legacy = {"architectures": ["PhiMoEForCausalLM"], "head_dim": 4, "rope_scaling": scaling}
    settings, checkpoint, rotary = phimoe_config(legacy)
    assert checkpoint["architectures"] == ["PhimoeForCausalLM"]
    assert checkpoint["rope_parameters"]["rope_type"] == "longrope"
    assert "rope_scaling" not in checkpoint
    assert settings["rope_parameters"]["rope_type"] == "default"
    assert rotary.short_factor == (1.0, 1.0)
    assert phimoe_config(checkpoint) == (settings, checkpoint, rotary)
    assert legacy["rope_scaling"]["type"] == "longrope"
