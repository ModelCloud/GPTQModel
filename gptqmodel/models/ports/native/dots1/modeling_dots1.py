# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dots1 checkpoint decoder implemented for GPT-QModel."""

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import OutputRecorder, create_masks_for_generate
from ..deepseek_v3 import modeling_deepseek_v3 as mla
from ..dense_attention import DenseGqaAttn
from ..llama.modeling_llama import LlamaRotaryEmbedding
from ..mistral import modeling_mistral as mistral
from ..qwen3 import modeling_qwen3 as qwen
from .configuration_dots1 import Dots1Config


class Dots1RMSNorm(mistral.MistralRMSNorm):
    pass


class Dots1RotaryEmbedding(LlamaRotaryEmbedding):
    pass


class Dots1MLP(mla.DeepseekV3MLP):
    pass


class Dots1Experts(mla.DeepseekV3Experts):
    pass


class Dots1Attn(DenseGqaAttn):
    norm_class = Dots1RMSNorm

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.layer_type = config.layer_types[layer_idx]
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        self.q_norm = self.norm_class(self.head_dim, config.rms_norm_eps)
        self.k_norm = self.norm_class(self.head_dim, config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        shape = (batch, length, -1, self.head_dim)
        q = self.q_norm(self.q(hidden_states).reshape(shape)).transpose(1, 2)
        k = self.k_norm(self.k(hidden_states).reshape(shape)).transpose(1, 2)
        v = self.v(hidden_states).reshape(shape).transpose(1, 2)
        if isinstance(attention_mask, dict):
            attention_mask = attention_mask[self.layer_type]
        q, k = qwen.apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attn = self.config.attention_plan.kernel or qwen.eager_attn_forward
        context, weights = attn(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.out(context.reshape(batch, length, -1)), weights


class Dots1TopkRouter(mla.DeepseekV3TopkRouter):
    pass


class Dots1MoE(mla.DeepseekV3MoE):
    experts_class = Dots1Experts
    router_class = Dots1TopkRouter
    mlp_class = Dots1MLP


class Dots1DecoderLayer(mla.DeepseekV3DecoderLayer):
    attn_class = Dots1Attn
    norm_class = Dots1RMSNorm
    moe_class = Dots1MoE
    mlp_class = Dots1MLP


class Dots1ModelBase(mla.DeepseekV3ModelBase):
    strict_fp32_patterns = ["e_score_correction_bias", "router.weight"]

    config_class = Dots1Config
    no_split_modules = ["Dots1DecoderLayer"]
    _can_record_outputs = {
        "hidden_states": Dots1DecoderLayer,
        "attentions": Dots1Attn,
        "router_logits": OutputRecorder(Dots1TopkRouter, index=0),
    }


class Dots1Model(Dots1ModelBase, mla.DeepseekV3Model):
    layer_class = Dots1DecoderLayer
    rotary_class = Dots1RotaryEmbedding
    norm_class = Dots1RMSNorm

    @staticmethod
    def prepare_attn_mask(config, states, mask, cache, position_ids, *, cu_seq_lens_q=None):
        return create_masks_for_generate(config, states, mask, cache, position_ids=position_ids)


class Dots1ForCausalLM(Dots1ModelBase, mla.DeepseekV3ForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    decoder_class = Dots1Model
