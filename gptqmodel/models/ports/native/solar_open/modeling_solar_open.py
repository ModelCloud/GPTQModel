# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Solar Open grouped-query decoder with shared and routed experts."""

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import OutputRecorder
from ..deepseek_v3 import modeling_deepseek_v3 as moe
from ..llama.modeling_llama import (
    LlamaAttn,
    apply_rotary_pos_emb,
    eager_attn_forward,
    repeat_kv,
    rotate_half,
)
from ..mistral.modeling_mistral import MistralDecoderLayer
from .configuration_solar_open import SolarOpenConfig


class SolarOpenMLP(moe.DeepseekV3MLP):
    pass


class SolarOpenTopkRouter(moe.DeepseekV3TopkRouter):
    pass


class SolarOpenExperts(moe.DeepseekV3Experts):
    pass


class SolarOpenMoE(moe.DeepseekV3MoE):
    experts_class = SolarOpenExperts
    router_class = SolarOpenTopkRouter
    mlp_class = SolarOpenMLP


class SolarOpenAttn(LlamaAttn):
    pass


class SolarOpenRMSNorm(moe.DeepseekV3RMSNorm):
    pass


class SolarOpenRotaryEmbedding(moe.DeepseekV3RotaryEmbedding):
    pass




class SolarOpenDecoderLayer(MistralDecoderLayer):
    attn_class = SolarOpenAttn
    mlp_class = SolarOpenMoE
    norm_class = SolarOpenRMSNorm


class SolarOpenModelBase(moe.DeepseekV3ModelBase):
    strict_fp32_patterns = ["e_score_correction_bias", "router.weight"]

    config_class = SolarOpenConfig
    no_split_modules = ["SolarOpenDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": SolarOpenDecoderLayer,
        "attentions": SolarOpenAttn,
        "router_logits": OutputRecorder(SolarOpenTopkRouter, index=0),
    }


class SolarOpenModel(SolarOpenModelBase, moe.DeepseekV3Model):
    layer_class = SolarOpenDecoderLayer
    rotary_class = SolarOpenRotaryEmbedding
    norm_class = SolarOpenRMSNorm


class SolarOpenForCausalLM(SolarOpenModelBase, moe.DeepseekV3ForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    decoder_class = SolarOpenModel


__all__ = ["SolarOpenModelBase", "SolarOpenModel", "SolarOpenForCausalLM"]
