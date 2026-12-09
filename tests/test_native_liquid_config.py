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
