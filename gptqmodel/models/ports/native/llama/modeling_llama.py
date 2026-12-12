# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for Llama checkpoints."""

from torch import nn
from transformers.generation import GenerationMixin
from transformers.modeling_layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.deprecation import deprecate_kwarg

from gptqmodel_torch.attention import eager_masked_grouped_attention as eager_attention_forward
from gptqmodel_torch.attention import repeat_kv as repeat_kv
from gptqmodel_torch.attention import split_heads
from gptqmodel_torch.llama_layers import LlamaRMSNorm as TorchLlamaRMSNorm
from gptqmodel_torch.nn import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.nn import rotate_half as rotate_half

from ...rotary import RotaryEmbedding
from ..auto import NativePreTrainedModel
from ..causal_lm_forward import IndexedCausalLMForward
from ..decoder_forward import CacheAliasPreNormForward, DenseDecoderForward
from ..dense_mlp import ActivatedGatedMLP
from .configuration_llama import LlamaConfig


class LlamaRMSNorm(TorchLlamaRMSNorm):
    pass


class LlamaMLP(ActivatedGatedMLP):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.intermediate_size, config.hidden_act, bias=config.mlp_bias)
        self.config = config


class LlamaRotaryEmbedding(RotaryEmbedding):
    pass


class LlamaAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.attention_heads // config.key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        query_width = self.head_dim * config.attention_heads
        kv_width = self.head_dim * config.key_value_heads
        self.q = nn.Linear(config.hidden_size, query_width, bias=config.attention_bias)
        self.k = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.out = nn.Linear(query_width, config.hidden_size, bias=config.attention_bias)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        query = split_heads(self.q(hidden_states), self.head_dim).transpose(1, 2)
        key = split_heads(self.k(hidden_states), self.head_dim).transpose(1, 2)
        value = split_heads(self.v(hidden_states), self.head_dim).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        if length == 1 and (decode := getattr(cache, "sealkv_decode", None)) is not None:
            context = decode(self, query, key, value, attention_mask, kwargs)
            if context is not None:
                return self.out(context.reshape(batch, length, -1)), None
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attention(
            self, query, key, value, attention_mask, scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0, **kwargs,
        )
        return self.out(context.reshape(batch, length, -1)), weights


class LlamaDecoderLayer(CacheAliasPreNormForward, GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = LlamaAttention(config, layer_idx)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(self.hidden_size, config.rms_norm_eps)


class LlamaPreTrainedModel(NativePreTrainedModel):
    config_class = LlamaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LlamaDecoderLayer"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {"hidden_states": LlamaDecoderLayer, "attentions": LlamaAttention}


class LlamaModel(DenseDecoderForward, LlamaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab
        self.token_embedding = nn.Embedding(self.vocab_size, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(LlamaDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class LlamaForCausalLM(IndexedCausalLMForward, LlamaPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = LlamaModel(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)
        self.post_init()


class LlamaForSequenceClassification(GenericForSequenceClassification, LlamaPreTrainedModel):
    def __init__(self, config):
        LlamaPreTrainedModel.__init__(self, config)
        self.num_labels = config.labels
        self.model = LlamaModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


class LlamaForQuestionAnswering(GenericForQuestionAnswering, LlamaPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        LlamaPreTrainedModel.__init__(self, config)
        self.transformer = LlamaModel(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()


class LlamaForTokenClassification(GenericForTokenClassification, LlamaPreTrainedModel):
    def __init__(self, config):
        LlamaPreTrainedModel.__init__(self, config)
        self.num_labels = config.labels
        self.model = LlamaModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=config.token_classification_bias)
        self.post_init()


__all__ = [
    "LlamaModel", "LlamaPreTrainedModel", "LlamaForCausalLM", "LlamaForSequenceClassification",
    "LlamaForQuestionAnswering", "LlamaForTokenClassification",
]
