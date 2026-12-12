# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ERNIE 4.5 decoder with interleaved rotary attention."""

from torch import nn
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from gptqmodel_torch.attention import eager_masked_grouped_attention as eager_attention_forward
from gptqmodel_torch.ernie45_layers import ernie_rotary_qk
from gptqmodel_torch.llama_layers import LlamaRMSNorm

from ...rotary import RotaryEmbedding
from ..auto import NativePreTrainedModel
from ..causal_lm_forward import SlicedCausalLMForward528
from ..decoder_forward import CausalMaskDecoderForward528, PreNormDecoderForward
from ..dense_mlp import ActivatedGatedMLP
from .configuration_ernie4_5 import Ernie4_5Config


class Ernie4_5RotaryEmbedding(RotaryEmbedding):
    pass


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    return ernie_rotary_qk(q, k, cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim))


class Ernie4_5Attention(nn.Module):
    @staticmethod
    def attention_head_dim(config):
        return config.head_dim

    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = self.attention_head_dim(config)
        self.scaling = self.head_dim ** -0.5
        self.num_key_value_groups = config.attention_heads // config.key_value_heads
        self.attention_dropout = 0.0
        self.is_causal = True
        query_width = config.attention_heads * self.head_dim
        kv_width = config.key_value_heads * self.head_dim
        self.q = nn.Linear(config.hidden_size, query_width, bias=config.use_bias)
        self.k = nn.Linear(config.hidden_size, kv_width, bias=config.use_bias)
        self.v = nn.Linear(config.hidden_size, kv_width, bias=config.use_bias)
        self.out = nn.Linear(query_width, config.hidden_size, bias=config.use_bias)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        shape = (batch, length, -1, self.head_dim)
        q = self.q(hidden_states).reshape(shape).transpose(1, 2)
        k = self.k(hidden_states).reshape(shape).transpose(1, 2)
        v = self.v(hidden_states).reshape(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attention(self, q, k, v, attention_mask, scaling=self.scaling, dropout=0.0, **kwargs)
        return self.out(context.reshape(batch, length, -1)), weights


class Ernie4_5MLP(ActivatedGatedMLP):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.intermediate_size, config.hidden_act, bias=config.use_bias)
        self.config = config


class Ernie4_5RMSNorm(LlamaRMSNorm):
    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Ernie4_5DecoderLayer(PreNormDecoderForward, GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Ernie4_5Attention(config, layer_idx)
        self.mlp = Ernie4_5MLP(config)
        self.input_layernorm = Ernie4_5RMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Ernie4_5RMSNorm(self.hidden_size, config.rms_norm_eps)


class Ernie4_5PreTrainedModel(NativePreTrainedModel):
    config_class = Ernie4_5Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Ernie4_5DecoderLayer"]
    _supports_flash_attn = _supports_sdpa = _supports_flex_attn = True
    _can_compile_fullgraph = _supports_attention_backend = True
    _can_record_outputs = {"hidden_states": Ernie4_5DecoderLayer, "attentions": Ernie4_5Attention}


class Ernie4_5Model(CausalMaskDecoderForward528, Ernie4_5PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab
        self.token_embedding = nn.Embedding(self.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(Ernie4_5DecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = Ernie4_5RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Ernie4_5RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class Ernie4_5ForCausalLM(SlicedCausalLMForward528, Ernie4_5PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Ernie4_5Model(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()


__all__ = ["Ernie4_5ForCausalLM", "Ernie4_5Model", "Ernie4_5PreTrainedModel"]
