# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for OLMo checkpoints."""

from torch import nn
from torch.nn import functional as F
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GenericForSequenceClassification
from transformers.utils.deprecation import deprecate_kwarg

from gptqmodel_torch.attention import eager_grouped_attention as eager_attention_forward
from gptqmodel_torch.attention import repeat_kv as repeat_kv
from gptqmodel_torch.nn import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.nn import rotate_half as rotate_half

from ...rotary import RotaryEmbedding
from ...runtime import ALL_ATTENTION_FUNCTIONS, GradientCheckpointingLayer
from ..auto import NativePreTrainedModel
from ..causal_lm_forward import IndexedCausalLMForward
from ..decoder_forward import CacheAliasPreNormForward, DenseDecoderForward
from ..dense_attention import DenseGqaAttention
from ..dense_mlp import DenseDecoderMLP
from .configuration_olmo import OlmoConfig


class OlmoLayerNorm(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.normalized_shape = (hidden_size,)

    def forward(self, hidden_states):
        return F.layer_norm(hidden_states.float(), self.normalized_shape).to(hidden_states.dtype)


class OlmoMLP(DenseDecoderMLP):
    pass


class OlmoRotaryEmbedding(RotaryEmbedding):
    pass


class OlmoAttention(DenseGqaAttention):

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]

        def project(linear):
            projected = linear(hidden_states)
            bound = self.config.clip_qkv
            if bound is not None:
                projected = projected.clamp(min=-bound, max=bound)
            return projected.reshape(batch, length, -1, self.head_dim).transpose(1, 2)

        query, key = apply_rotary_pos_emb(project(self.q), project(self.k), *position_embeddings)
        value = project(self.v)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attention(
            self, query, key, value, attention_mask, scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0, **kwargs,
        )
        return self.out(context.reshape(batch, length, -1)), weights


class OlmoDecoderLayer(CacheAliasPreNormForward, GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = OlmoAttention(config, layer_idx)
        self.mlp = OlmoMLP(config)
        self.input_layernorm = OlmoLayerNorm(self.hidden_size)
        self.post_attention_layernorm = OlmoLayerNorm(self.hidden_size)


class OlmoPreTrainedModel(NativePreTrainedModel):
    config_class = OlmoConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["OlmoDecoderLayer"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {"hidden_states": OlmoDecoderLayer, "attentions": OlmoAttention}


class OlmoModel(DenseDecoderForward, OlmoPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab
        self.token_embedding = nn.Embedding(self.vocab_size, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(OlmoDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = OlmoLayerNorm(config.hidden_size)
        self.rotary_emb = OlmoRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class OlmoForCausalLM(IndexedCausalLMForward, OlmoPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = OlmoModel(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)
        self.post_init()


class OlmoForSequenceClassification(GenericForSequenceClassification, OlmoPreTrainedModel):
    def __init__(self, config):
        OlmoPreTrainedModel.__init__(self, config)
        self.num_labels = config.labels
        self.model = OlmoModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


__all__ = ["OlmoForCausalLM", "OlmoForSequenceClassification", "OlmoModel", "OlmoPreTrainedModel"]
