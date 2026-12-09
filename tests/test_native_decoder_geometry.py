# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest

from gptqmodel.models.ports.native.afmoe.configuration_afmoe import AfmoeConfig
from gptqmodel.models.ports.native.apertus.configuration_apertus import ApertusConfig
from gptqmodel.models.ports.native.cohere.configuration_cohere import CohereConfig
from gptqmodel.models.ports.native.dots1.configuration_dots1 import Dots1Config
from gptqmodel.models.ports.native.exaone4.configuration_exaone4 import Exaone4Config
from gptqmodel.models.ports.native.glm.configuration_glm import GlmConfig
from gptqmodel.models.ports.native.glm4_moe.configuration_glm4_moe import Glm4MoeConfig
from gptqmodel.models.ports.native.gpt_neox.configuration_gpt_neox import GPTNeoXConfig
from gptqmodel.models.ports.native.granite.configuration_granite import GraniteConfig
from gptqmodel.models.ports.native.hy_v3.configuration_hy_v3 import HYV3Config
from gptqmodel.models.ports.native.minimax.configuration_minimax import MiniMaxConfig
from gptqmodel.models.ports.native.olmo.configuration_olmo import OlmoConfig
from gptqmodel.models.ports.native.olmo2.configuration_olmo2 import Olmo2Config
from gptqmodel.models.ports.native.olmo3.configuration_olmo3 import Olmo3Config
from gptqmodel.models.ports.native.phi.configuration_phi import PhiConfig
from gptqmodel.models.ports.native.phi3.configuration_phi3 import Phi3Config
from gptqmodel.models.ports.native.qwen2.configuration_qwen2 import Qwen2Config
from gptqmodel.models.ports.native.qwen2_moe.configuration_qwen2_moe import Qwen2MoeConfig
from gptqmodel.models.ports.native.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from gptqmodel.models.ports.native.smollm3.configuration_smollm3 import SmolLM3Config
from gptqmodel.models.ports.native.stablelm.configuration_stablelm import StableLmConfig
from gptqmodel.models.ports.native.starcoder2.configuration_starcoder2 import Starcoder2Config


@pytest.mark.parametrize("config_cls", [
    AfmoeConfig,
    ApertusConfig,
    CohereConfig,
    Dots1Config,
    Exaone4Config,
    GPTNeoXConfig,
    Glm4MoeConfig,
    GlmConfig,
    GraniteConfig,
    MiniMaxConfig,
    Olmo2Config,
    Olmo3Config,
    OlmoConfig,
    Phi3Config,
    PhiConfig,
    Qwen2Config,
    Qwen2MoeConfig,
    Qwen3MoeConfig,
    SmolLM3Config,
    StableLmConfig,
    Starcoder2Config,
])
def test_load_overrides_precede_head_width_derivation(config_cls, tmp_path):
    checkpoint = {"hidden_size": 32, "num_attention_heads": 4, "head_dim": None}
    config, unused = config_cls.from_dict(checkpoint, hidden_size=64, return_unused_kwargs=True, unrelated=True)
    assert config.head_dim == 16
    assert checkpoint["hidden_size"] == 32
    assert unused == {"unrelated": True}
    config.save_pretrained(tmp_path)
    assert config_cls.from_pretrained(tmp_path).head_dim == 16
    assert config_cls.from_dict(checkpoint, hidden_size=64, head_dim=12).head_dim == 12


def test_layer_count_override_precedes_hy_v3_schedule():
    config = HYV3Config.from_dict({"num_hidden_layers": 1}, num_hidden_layers=3)
    assert config.layer_types == ["full_attention"] * 3


def test_minimax_zero_head_width_uses_checkpoint_geometry():
    config = MiniMaxConfig.from_dict({"head_dim": 0, "hidden_size": 32, "num_attention_heads": 4}, hidden_size=64)
    assert config.head_dim == 16


def test_qwen_omni_thinker_width_round_trip(tmp_path):
    from gptqmodel.models.ports.native.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeTextConfig

    config = Qwen3OmniMoeTextConfig()
    assert config.head_dim is None
    assert config.attention_head_dim == 73
    config.save_pretrained(tmp_path)
    restored = Qwen3OmniMoeTextConfig.from_pretrained(tmp_path)
    assert restored.attention_head_dim == 73
    overridden = Qwen3OmniMoeTextConfig.from_pretrained(tmp_path, hidden_size=1792)
    assert overridden.attention_head_dim == 64
    explicit = Qwen3OmniMoeTextConfig.from_pretrained(tmp_path, head_dim=128)
    assert explicit.attention_head_dim == 128
