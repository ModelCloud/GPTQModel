# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest

from gptqmodel.models.ports.native.deepseek_v2.configuration_deepseek_v2 import DeepseekV2Config
from gptqmodel.models.ports.native.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config
from gptqmodel.models.ports.native.deepseek_v32.configuration_deepseek_v32 import DeepseekV32Config
from gptqmodel.models.ports.native.glm4_moe_lite.configuration_glm4_moe_lite import Glm4MoeLiteConfig
from gptqmodel.models.ports.native.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
from gptqmodel.models.ports.native.longcat_flash.configuration_longcat_flash import LongcatFlashConfig
from gptqmodel.models.ports.native.minicpm3.configuration_minicpm3 import MiniCPM3Config
from gptqmodel_torch.mla_config import LatentProjectionConfig


@pytest.mark.parametrize("family", [DeepseekV2Config, DeepseekV3Config, DeepseekV32Config, LongcatFlashConfig,
                                    MiniCPM3Config, Glm4MoeLiteConfig, GlmMoeDsaConfig])
def test_typed_projection_wire_and_updates(family):
    projection = LatentProjectionConfig(16, 32, 24, 48, 64)
    wire = projection.to_checkpoint()
    original = family(**wire)
    modern = family(latent_projection=projection)
    assert modern.latent_projection == original.latent_projection == projection
    assert wire.keys().isdisjoint(vars(modern))
    assert modern.to_dict() == original.to_dict()
    assert modern.to_diff_dict() == original.to_diff_dict()
    modern.kv_lora_rank = 96
    assert modern.latent_projection.key_value_rank == 96
    assert modern.to_dict()["kv_lora_rank"] == 96
    with pytest.raises(ValueError, match="Conflicting"):
        family(latent_projection={"rotary_dim": 16}, qk_rope_head_dim=32)


@pytest.mark.parametrize("family", [DeepseekV2Config, DeepseekV3Config])
def test_direct_queries_preserve_explicit_null(family):
    config = family(latent_projection={"query_rank": None})
    assert config.latent_projection.query_rank is None
    assert config.to_dict()["q_lora_rank"] is None
