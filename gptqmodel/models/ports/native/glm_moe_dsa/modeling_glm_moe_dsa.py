# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM mixture-of-experts decoder built on the shared grouped router and expert kernels."""

from gptqmodel.capabilities import FEATURE, FLASH
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.mla import scaled_index_scores
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import OutputRecorder
from ..deepseek_v3 import modeling_deepseek_v3 as core
from ..deepseek_v32 import modeling_deepseek_v32 as indexed
from .configuration_glm_moe_dsa import GlmMoeDsaConfig


class GlmMoeDsaRMSNorm(core.DeepseekV3RMSNorm):
    pass


class GlmMoeDsaIndexer(indexed.DeepseekV32Indexer):
    rotate = staticmethod(core.apply_rotary_pos_emb_interleave)

    def combine_scores(self, dot, weights):
        return scaled_index_scores(dot, weights, self.head_dim)


class GlmMoeDsaAttn(core.DeepseekV3Attn):
    norm_class = GlmMoeDsaRMSNorm

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.skip_topk = config.indexer_types[layer_idx] == "shared"
        if not self.skip_topk:
            self.indexer = GlmMoeDsaIndexer(config, layer_idx)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None,
                prev_topk_indices=None, **kwargs):
        if self.skip_topk and prev_topk_indices is None:
            raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
        query, key, value, latent = self._project_attn(hidden_states, position_embeddings, cache)
        indices = prev_topk_indices if self.skip_topk else self.indexer(
            hidden_states, latent, position_embeddings, attention_mask, cache=cache,
        )
        mask = indexed.indexed_attn_mask(query, indices, key.shape[-2], self.config.resolved_attn)
        output, weights = self._attend(hidden_states, query, key, value, mask, **kwargs)
        return output, weights, indices


class GlmMoeDsaRotaryEmbedding(core.DeepseekV3RotaryEmbedding):
    pass


class GlmMoeDsaTopkRouter(core.DeepseekV3TopkRouter):
    pass


class GlmMoeDsaExperts(core.DeepseekV3Experts):
    pass


class GlmMoeDsaMLP(core.DeepseekV3MLP):
    pass


class GlmMoeDsaMoE(core.DeepseekV3MoE):
    experts_class = GlmMoeDsaExperts
    router_class = GlmMoeDsaTopkRouter
    mlp_class = GlmMoeDsaMLP


class GlmMoeDsaDecoderLayer(core.DeepseekV3DecoderLayer):
    attn_class = GlmMoeDsaAttn
    norm_class = GlmMoeDsaRMSNorm
    mlp_class = GlmMoeDsaMLP
    moe_class = GlmMoeDsaMoE

    def forward(self, hidden_states, **kwargs):
        attended, _, indices = self.self_attn(hidden_states=self.input_layernorm(hidden_states), **kwargs)
        residual = hidden_states + attended
        return residual + self.mlp(self.post_attn_layernorm(residual)), indices


class GlmMoeDsaModelBase(core.DeepseekV3ModelBase):
    strict_fp32_patterns = ["e_score_correction_bias", "router.weight"]
    attn_features = core.DeepseekV3ModelBase.attn_features - FLASH - {FEATURE.ATTN_FLEX}
    fp32_patterns = ["indexer.weights_proj"]
    _keys_to_ignore_on_load_unexpected = [r"model\.layers\.78.*"]
    config_class = GlmMoeDsaConfig
    no_split_modules = ["GlmMoeDsaDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": GlmMoeDsaDecoderLayer,
        "attentions": GlmMoeDsaAttn,
        "router_logits": OutputRecorder(GlmMoeDsaTopkRouter, index=0),
    }


class GlmMoeDsaModel(GlmMoeDsaModelBase, indexed.DeepseekV32Model):
    norm_class = GlmMoeDsaRMSNorm
    layer_class = GlmMoeDsaDecoderLayer
    rotary_class = GlmMoeDsaRotaryEmbedding

    def _forward_layers(self, hidden_states, **layer_kwargs):
        indices = None
        for layer in self.layers:
            hidden_states, indices = layer(hidden_states, prev_topk_indices=indices, **layer_kwargs)
        return hidden_states


class GlmMoeDsaForCausalLM(GlmMoeDsaModelBase, core.DeepseekV3ForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    decoder_class = GlmMoeDsaModel


__all__ = ["GlmMoeDsaForCausalLM", "GlmMoeDsaModel", "GlmMoeDsaModelBase"]
