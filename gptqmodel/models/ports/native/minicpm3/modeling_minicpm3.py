# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM3 decoder with scaled residuals and low-rank key/value attention."""

from math import sqrt
import torch
from torch import nn
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import slice_logits_to_keep
from transformers.utils.generic import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from ..deepseek_v3 import modeling_deepseek_v3 as latent
from ..granite import modeling_granite as granite
from ..llama.modeling_llama import (
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    rotate_half,
    repeat_kv,
    eager_attention_forward,
)
from ..mistral.modeling_mistral import MistralForSequenceClassification
from .configuration_minicpm3 import MiniCPM3Config


class MiniCPM3ScaledWordEmbedding(nn.Embedding):
    def __init__(self, num_embeddings, embedding_dim, padding_idx, embed_scale=1.0):
        super().__init__(num_embeddings, embedding_dim, padding_idx)
        self.scalar_embed_scale = embed_scale
        self.register_buffer("embed_scale", torch.tensor(embed_scale, dtype=torch.float32), persistent=False)

    def forward(self, input_ids):
        return super().forward(input_ids) * self.embed_scale


class MiniCPM3RMSNorm(latent.DeepseekV3RMSNorm):
    pass


class MiniCPM3RotaryEmbedding(LlamaRotaryEmbedding):
    pass


class MiniCPM3MLP(latent.DeepseekV3MLP):
    pass


class MiniCPM3Attention(latent.DeepseekV3Attention):
    norm_class = MiniCPM3RMSNorm
    interleaved = False


class MiniCPM3DecoderLayer(granite.GraniteDecoderLayer):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.residual_scale = self.residual_multiplier = config.scale_depth / sqrt(config.num_hidden_layers)
        self.self_attn = MiniCPM3Attention(config, layer_idx)
        self.mlp = MiniCPM3MLP(config)
        self.input_layernorm = MiniCPM3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = MiniCPM3RMSNorm(config.hidden_size, config.rms_norm_eps)


class MiniCPM3PreTrainedModel(granite.GranitePreTrainedModel):
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, MiniCPM3ScaledWordEmbedding):
            module.embed_scale.fill_(module.scalar_embed_scale)

    config_class = MiniCPM3Config
    _no_split_modules = ["MiniCPM3DecoderLayer"]
    _can_record_outputs = {"hidden_states": MiniCPM3DecoderLayer, "attentions": MiniCPM3Attention}


class MiniCPM3Model(MiniCPM3PreTrainedModel, granite.GraniteModel):
    def __init__(self, config):
        MiniCPM3PreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embedding_multiplier = 1.0
        self.embed_tokens = MiniCPM3ScaledWordEmbedding(
            config.vocab_size, config.hidden_size, config.pad_token_id, config.scale_emb
        )
        self.layers = nn.ModuleList(MiniCPM3DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = MiniCPM3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = MiniCPM3RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class MiniCPM3ForCausalLM(MiniCPM3PreTrainedModel, granite.GraniteForCausalLM):
    model_class = MiniCPM3Model

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        out = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        h = slice_logits_to_keep(out.last_hidden_state, logits_to_keep)
        logits = self.lm_head(h / (self.config.hidden_size / self.config.dim_model_base))
        loss = (
            self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
            if labels is not None
            else None
        )
        return CausalLMOutputWithPast(
            loss=loss, logits=logits, cache=out.cache, attentions=out.attentions, hidden_states=out.hidden_states
        )


class MiniCPM3ForSequenceClassification(MiniCPM3PreTrainedModel, MistralForSequenceClassification):
    decoder_class = MiniCPM3Model


__all__ = ["MiniCPM3PreTrainedModel", "MiniCPM3Model", "MiniCPM3ForCausalLM", "MiniCPM3ForSequenceClassification"]
