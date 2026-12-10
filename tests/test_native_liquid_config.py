# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel.models.ports.native.lfm2.configuration_lfm2 import Lfm2Config
from gptqmodel.models.ports.native.lfm3.configuration_lfm3 import Lfm3Config


def test_liquid_checkpoint_overrides_precede_layer_construction(tmp_path):
    raw = {"num_hidden_layers": 2, "layer_types": ["full_attention", "conv"], "hidden_size": 64,
           "num_attention_heads": 4, "intermediate_size": 48, "block_multiple_of": 16}
    config = Lfm2Config.from_dict(raw, num_attention_heads=8, intermediate_size=96, gating="per-element")
    assert config.head_dim == 8
    assert config.num_attention_heads_per_layer == [8, 8]
    assert config.ffn_width == 64
    assert config.attention_gate_mode == "per-element"
    config.save_pretrained(tmp_path)
    restored = Lfm2Config.from_pretrained(tmp_path)
    assert (restored.ffn_width, restored.attention_gate_mode) == (64, "per-element")
    assert Lfm3Config.from_dict({}, use_attention_gate=False, gating="per-element").attention_gate_mode is None


def test_legacy_liquid_width_and_gate_respect_loader_overrides():
    raw = {"block_ff_dim": 96, "use_attention_gate": True, "block_auto_adjust_ff_dim": False}
    config, unused = Lfm2Config.from_dict(raw, intermediate_size=80, use_attention_gate=False, return_unused_kwargs=True)
    assert config.ffn_width == 80
    assert config.attention_gate_mode is None
    assert raw == {"block_ff_dim": 96, "use_attention_gate": True, "block_auto_adjust_ff_dim": False}
    assert unused == {}


def test_stock_transformers_liquid_config_builds_decoder_layers():
    from transformers import Lfm2Config as StockLfm2Config
    from transformers import Lfm3Config as StockLfm3Config

    from gptqmodel.models.ports.native.lfm2.modeling_lfm2 import Lfm2ForCausalLM
    from gptqmodel.models.ports.native.lfm3.modeling_lfm3 import Lfm3ForCausalLM

    lfm3 = StockLfm3Config(
        vocab_size=32, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, layer_types=["conv", "full_attention"],
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    model = Lfm3ForCausalLM(lfm3)
    # The port normalizes its own copy of the config; the caller's object is untouched.
    assert model.config.ffn_width == 48
    assert model.config.attention_gate_mode == "per-head"
    assert model.config.num_attention_heads_per_layer == [4, 4]

    lfm2 = StockLfm2Config(
        vocab_size=32, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, layer_types=["conv", "full_attention"],
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    model = Lfm2ForCausalLM(lfm2)
    assert model.config.attention_gate_mode is None
    assert model.config.num_attention_heads_per_layer == [4, 4]


def test_liquid_ffn_rounding_matches_across_loaders():
    from gptqmodel_torch.lfm_config import lfm2_config

    fields = {"layers_hidden": 2, "intermediate_size": 17, "block_ffn_dim_multiplier": 1.5, "block_multiple_of": 8}
    typed = Lfm2Config(**fields)
    standalone = lfm2_config(fields)
    assert typed.ffn_width == standalone["intermediate_size"] == 16
    assert typed.intermediate_size == fields["intermediate_size"] == 17
