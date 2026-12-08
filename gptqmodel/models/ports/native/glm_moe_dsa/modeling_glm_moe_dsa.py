# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM mixture-of-experts decoder built on the shared grouped router and expert kernels."""

from transformers.utils.output_capturing import OutputRecorder

from ..deepseek_v3 import modeling_deepseek_v3 as core
from ..deepseek_v32 import modeling_deepseek_v32 as indexed
from .configuration_glm_moe_dsa import GlmMoeDsaConfig


class GlmMoeDsaRMSNorm(core.DeepseekV3RMSNorm):
    pass


class GlmMoeDsaIndexer(indexed.DeepseekV32Indexer):
    rotate = staticmethod(core.apply_rotary_pos_emb_interleave)


class GlmMoeDsaAttention(indexed.DeepseekV32Attention):
    norm_class = GlmMoeDsaRMSNorm

    def __init__(self, config, layer_idx):
        core.DeepseekV3Attention.__init__(self, config, layer_idx)
        self.indexer = GlmMoeDsaIndexer(config, layer_idx)


class GlmMoeDsaRotaryEmbedding(core.DeepseekV3RotaryEmbedding):
    pass


class GlmMoeDsaTopkRouter(core.DeepseekV3TopkRouter):
    def __init__(self, config):
        super().__init__(config)
        self.top_k = config.num_experts_per_tok
        self.num_group = config.n_group
        self.topk_group = config.topk_group


class GlmMoeDsaExperts(core.DeepseekV3Experts):
    pass


class GlmMoeDsaMLP(core.DeepseekV3MLP):
    pass


class GlmMoeDsaMoE(core.DeepseekV3MoE):
    experts_class = GlmMoeDsaExperts
    router_class = GlmMoeDsaTopkRouter
    mlp_class = GlmMoeDsaMLP


class GlmMoeDsaDecoderLayer(core.DeepseekV3DecoderLayer):
    attention_class = GlmMoeDsaAttention
    norm_class = GlmMoeDsaRMSNorm
    mlp_class = GlmMoeDsaMLP
    moe_class = GlmMoeDsaMoE


class GlmMoeDsaPreTrainedModel(core.DeepseekV3PreTrainedModel):
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "gate.weight"]
    _supports_flash_attn = False
    _supports_flex_attn = False
    _keep_in_fp32_modules = ["indexer.weights_proj"]
    _keys_to_ignore_on_load_unexpected = [r"model\.layers\.78.*"]
    config_class = GlmMoeDsaConfig
    _no_split_modules = ["GlmMoeDsaDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": GlmMoeDsaDecoderLayer,
        "attentions": GlmMoeDsaAttention,
        "router_logits": OutputRecorder(GlmMoeDsaTopkRouter, index=0),
    }


class GlmMoeDsaModel(GlmMoeDsaPreTrainedModel, indexed.DeepseekV32Model):
    norm_class = GlmMoeDsaRMSNorm
    layer_class = GlmMoeDsaDecoderLayer
    rotary_class = GlmMoeDsaRotaryEmbedding


class GlmMoeDsaForCausalLM(GlmMoeDsaPreTrainedModel, core.DeepseekV3ForCausalLM):
    decoder_class = GlmMoeDsaModel


__all__ = ["GlmMoeDsaForCausalLM", "GlmMoeDsaModel", "GlmMoeDsaPreTrainedModel"]
