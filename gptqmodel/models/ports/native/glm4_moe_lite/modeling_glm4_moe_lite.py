# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM mixture-of-experts decoder built on the shared grouped router and expert kernels."""

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import OutputRecorder
from ..deepseek_v3 import modeling_deepseek_v3 as core
from .configuration_glm4_moe_lite import Glm4MoeLiteConfig


class Glm4MoeLiteRMSNorm(core.DeepseekV3RMSNorm):
    pass


class Glm4MoeLiteAttn(core.DeepseekV3Attn):
    norm_class = Glm4MoeLiteRMSNorm


class Glm4MoeLiteRotaryEmbedding(core.DeepseekV3RotaryEmbedding):
    pass


class Glm4MoeLiteTopkRouter(core.DeepseekV3TopkRouter):
    pass


class Glm4MoeLiteExperts(core.DeepseekV3Experts):
    pass


class Glm4MoeLiteMLP(core.DeepseekV3MLP):
    pass


class Glm4MoeLiteMoE(core.DeepseekV3MoE):
    experts_class = Glm4MoeLiteExperts
    router_class = Glm4MoeLiteTopkRouter
    mlp_class = Glm4MoeLiteMLP


class Glm4MoeLiteDecoderLayer(core.DeepseekV3DecoderLayer):
    attn_class = Glm4MoeLiteAttn
    norm_class = Glm4MoeLiteRMSNorm
    mlp_class = Glm4MoeLiteMLP
    moe_class = Glm4MoeLiteMoE


class Glm4MoeLiteModelBase(core.DeepseekV3ModelBase):
    strict_fp32_patterns = ["e_score_correction_bias", "router.weight"]
    _keys_to_ignore_on_load_unexpected = [r"model\.layers\.47.*"]
    config_class = Glm4MoeLiteConfig
    no_split_modules = ["Glm4MoeLiteDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": Glm4MoeLiteDecoderLayer,
        "attentions": Glm4MoeLiteAttn,
        "router_logits": OutputRecorder(Glm4MoeLiteTopkRouter, index=0),
    }


class Glm4MoeLiteModel(Glm4MoeLiteModelBase, core.DeepseekV3Model):
    norm_class = Glm4MoeLiteRMSNorm
    layer_class = Glm4MoeLiteDecoderLayer
    rotary_class = Glm4MoeLiteRotaryEmbedding


class Glm4MoeLiteForCausalLM(Glm4MoeLiteModelBase, core.DeepseekV3ForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    decoder_class = Glm4MoeLiteModel


__all__ = ["Glm4MoeLiteForCausalLM", "Glm4MoeLiteModel", "Glm4MoeLiteModelBase"]
