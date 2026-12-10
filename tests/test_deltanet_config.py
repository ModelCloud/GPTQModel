# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest

from gptqmodel.models.ports.agnes.configuration_agnes import AgnesTextConfig
from gptqmodel.models.ports.lara_mini import LaraMiniConfig
from gptqmodel.models.ports.native.olmo_hybrid.configuration_olmo_hybrid import OlmoHybridConfig
from gptqmodel.models.ports.native.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from gptqmodel.models.ports.native.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from gptqmodel.models.ports.native.qwen3_next.configuration_qwen3_next import Qwen3NextConfig
from gptqmodel.models.ports.native.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from gptqmodel.models.ports.qwen4.configuration_qwen4 import Qwen4TextConfig
from gptqmodel_torch.deltanet_config import DeltaNetConfig
from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions


@pytest.mark.parametrize("cls", [Qwen3NextConfig, Qwen3_5TextConfig, Qwen3_5MoeTextConfig, Qwen4TextConfig,
                                 Qwen4ExpTextConfig, OlmoHybridConfig, AgnesTextConfig, LaraMiniConfig])
def test_projection_geometry_config(cls, tmp_path):
    fields = {"key_heads": 2, "value_heads": 6, "key_head_dim": 8, "value_head_dim": 12, "conv_kernel_dim": 3}
    wires = DeltaNetConfig(**fields).to_checkpoint()
    config = cls(delta_net=fields)
    assert config.to_dict() == cls(**wires).to_dict()
    assert not wires.keys() & vars(config).keys()
    assert (config.delta_net.key_dim, config.delta_net.value_dim, config.delta_net.conv_dim) == (16, 72, 104)
    config.delta_net = {"key_heads": 5, "value_heads": 10}
    assert config.delta_net.key_heads == 5
    assert config.delta_net.value_head_dim == 12
    with pytest.raises(ValueError, match="multiple"):
        config.delta_net = {"key_heads": 7, "value_heads": 8}
    assert config.delta_net.key_heads == 5
    config.linear_conv_kernel_dim = 2
    config.save_pretrained(tmp_path)
    assert cls.from_pretrained(tmp_path).delta_net == config.delta_net
    with pytest.raises(ValueError, match="Conflicting"):
        cls(delta_net=fields, linear_key_head_dim=9)
    source = {"model_type": cls.model_type, **wires}
    normalized = model_dimensions(source)
    assert vars(normalized["delta_net"]) == fields
    assert checkpoint_dimensions(normalized, source=source) == source


def test_olmo_derived_geometry_and_lara_family_defaults():
    assert OlmoHybridConfig().delta_net == OlmoHybridConfig.DeltaNetConfig()
    source = {"model_type": "olmo_hybrid", "hidden_size": 128, "num_attention_heads": 8,
              "linear_num_key_heads": 4, "linear_key_head_dim": None}
    config = model_dimensions(source)
    assert config["delta_net"] == OlmoHybridConfig(**source).delta_net
    assert config["delta_net"].key_head_dim == 24
    assert config["delta_net"].value_head_dim == 48
    assert checkpoint_dimensions(config, source=source) == source
    assert model_dimensions({"model_type": "lara_mini"})["delta_net"].key_heads == 8
    assert model_dimensions({"model_type": "agnes", "text_config": {}})["text_config"]["delta_net"].value_heads == 48


def test_qwen4_preset_group_override():
    from gptqmodel.models.definitions.qwen4 import qwen4_35b_text_config

    config = qwen4_35b_text_config(delta_net={"value_heads": 48})
    assert config.delta_net == DeltaNetConfig(value_heads=48)
