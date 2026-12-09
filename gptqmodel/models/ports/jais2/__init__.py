# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""JAIS 2 decoder with affine layer normalization and a squared-ReLU MLP."""
from torch import nn
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer

from gptqmodel_torch.activations import ACT2FN

from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
    LlamaPreTrainedModel,
    LlamaRotaryEmbedding,
)


class Jais2Config(LlamaConfig):
    model_type = "jais2"
    hidden_size: int = 3328
    num_attention_heads: int = 26
    num_hidden_layers: int = 32
    intermediate_size: int = 26624
    vocab_size: int = 150272
    hidden_act: str = "relu2"
    layer_norm_eps: float = 1e-5
    max_position_embeddings: int = 8192
    bos_token_id: int = 0
    eos_token_id: int = 150024
    mlp_bias: bool = True
    attention_bias: bool = True
    base_model_tp_plan = {k: v for k, v in LlamaConfig.base_model_tp_plan.items() if "gate_proj" not in k}


class Jais2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)
        self.act = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        return self.down_proj(self.act(self.up_proj(hidden_states)))


class Jais2DecoderLayer(GradientCheckpointingLayer):
    forward = LlamaDecoderLayer.forward

    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = LlamaAttention(config, layer_idx)
        self.mlp = Jais2MLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)


class Jais2Model(LlamaPreTrainedModel):
    config_class = Jais2Config
    _no_split_modules = ["Jais2DecoderLayer"]
    _can_record_outputs = {"hidden_states": Jais2DecoderLayer, "attentions": LlamaAttention}
    forward = LlamaModel.forward

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(Jais2DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()


class Jais2ForCausalLM(LlamaPreTrainedModel, GenerationMixin):
    forward = LlamaForCausalLM.forward
    _tied_weights_keys = LlamaForCausalLM._tied_weights_keys
    _tp_plan = LlamaForCausalLM._tp_plan
    _pp_plan = LlamaForCausalLM._pp_plan
    _fsdp_plan = LlamaForCausalLM._fsdp_plan
    config_class = Jais2Config
    _no_split_modules = Jais2Model._no_split_modules
    _can_record_outputs = Jais2Model._can_record_outputs

    def __init__(self, config):
        super().__init__(config)
        self.model = Jais2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
