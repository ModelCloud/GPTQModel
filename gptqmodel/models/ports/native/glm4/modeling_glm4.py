# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for Glm4 checkpoints."""

from torch import nn
from transformers.generation import GenerationMixin
from transformers.modeling_layers import (
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from transformers.utils.deprecation import deprecate_kwarg

from gptqmodel_torch.activations import ACT2FN

from ..auto import NativePreTrainedModel
from ..causal_lm_forward import IndexedCausalLMForward
from ..decoder_forward import DenseDecoderForward
from ..glm.modeling_glm import GlmAttention
from ..llama.modeling_llama import LlamaRMSNorm
from ..phi.modeling_phi import PhiRotaryEmbedding
from ..qwen2.modeling_qwen2 import eager_attention_forward
from .configuration_glm4 import Glm4Config


class Glm4RMSNorm(LlamaRMSNorm):
    pass


class Glm4RotaryEmbedding(PhiRotaryEmbedding):
    pass


class Glm4MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_up_proj = nn.Linear(config.hidden_size, config.intermediate_size * 2, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.activation_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        gate, up = self.gate_up_proj(hidden_states).chunk(2, dim=-1)
        return self.down_proj(self.activation_fn(gate) * up)


class Glm4Attention(GlmAttention):
    eager_attention = staticmethod(eager_attention_forward)


class Glm4DecoderLayer(GradientCheckpointingLayer):
    mlp_class = Glm4MLP

    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Glm4Attention(config, layer_idx)
        self.mlp = self.mlp_class(config)
        self.input_layernorm = Glm4RMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Glm4RMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_self_attn_layernorm = Glm4RMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_mlp_layernorm = Glm4RMSNorm(self.hidden_size, config.rms_norm_eps)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=False,
        position_embeddings=None,
        **kwargs,
    ):
        update, _ = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
            **kwargs,
        )
        residual = hidden_states + self.post_self_attn_layernorm(update)
        return residual + self.post_mlp_layernorm(self.mlp(self.post_attention_layernorm(residual)))


class Glm4PreTrainedModel(NativePreTrainedModel):
    config_class = Glm4Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Glm4DecoderLayer"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {"hidden_states": Glm4DecoderLayer, "attentions": Glm4Attention}


class Glm4Model(DenseDecoderForward, Glm4PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(self.vocab_size, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(Glm4DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = Glm4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Glm4RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class Glm4ForCausalLM(IndexedCausalLMForward, Glm4PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Glm4Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)
        self.post_init()


class Glm4ForSequenceClassification(GenericForSequenceClassification, Glm4PreTrainedModel):
    def __init__(self, config):
        Glm4PreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.model = Glm4Model(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


class Glm4ForTokenClassification(GenericForTokenClassification, Glm4PreTrainedModel):
    def __init__(self, config):
        Glm4PreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.model = Glm4Model(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(
            config.hidden_size, self.num_labels, bias=config.token_classification_bias
        )
        self.post_init()


__all__ = [
    "Glm4Model",
    "Glm4PreTrainedModel",
    "Glm4ForCausalLM",
    "Glm4ForSequenceClassification",
    "Glm4ForTokenClassification",
]
